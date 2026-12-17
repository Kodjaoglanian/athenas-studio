use std::sync::Arc;
use std::time::Duration;

use axum::{
    extract::{ConnectInfo, Path, State},
    http::{HeaderMap, StatusCode},
    middleware::{from_fn, from_fn_with_state},
    response::sse::{Event, KeepAlive},
    response::{IntoResponse, Response, Sse},
    routing::{get, post},
    Json, Router,
};
use serde::{Deserialize, Serialize};
use tokio::sync::Semaphore;
use tower_http::{
    compression::CompressionLayer, cors::CorsLayer, limit::RequestBodyLimitLayer,
    timeout::TimeoutLayer,
};

use athenas_core::ServerConfig;
use athenas_inference::{
    Backend, BackendFactory, ChatMessage, ChatRequest, CompletionRequest, ContentPart,
    EmbeddingRequest, MessageContent, ModelLoadConfig, Role, StreamChunk, TokenizeRequest,
};

use crate::api_keys::{AuthResult, SharedApiKeyManager};
use crate::audit_log::{AuditEntry, SharedAuditLogger};
use crate::metrics::{metrics_middleware, SharedMetrics};
use crate::middleware::{
    ip_filter_middleware, rate_limit_middleware, request_logging_middleware, IpFilterConfig,
    SharedRateLimiter,
};
use crate::model_manager::SharedModelManager;
use crate::model_router::SharedModelRouter;
use crate::semantic_cache::SharedSemanticCache;
use crate::session_manager::{SessionInfo, SharedSessionManager};
use crate::slot_manager::SlotManager;
use crate::vector_store::SharedVectorStore;

#[derive(Clone)]
struct AppState {
    model_manager: SharedModelManager,
    session_manager: SharedSessionManager,
    slot_manager: Option<Arc<SlotManager>>,
    api_key_manager: Option<SharedApiKeyManager>,
    model_router: Option<SharedModelRouter>,
    audit_logger: Option<SharedAuditLogger>,
    vector_store: Option<SharedVectorStore>,
    semantic_cache: Option<SharedSemanticCache>,
    metrics: SharedMetrics,
    semaphore: Arc<Semaphore>,
    start_time: std::time::Instant,
    /// Number of requests currently waiting for a semaphore permit.
    waiting_requests: Arc<std::sync::atomic::AtomicU32>,
    /// Number of requests currently holding a permit (active inference).
    active_requests: Arc<std::sync::atomic::AtomicU32>,
    /// Whether to include queue position headers in responses.
    queue_visibility: bool,
    /// Whether system package managers may install missing libraries
    /// (libgomp, Vulkan loader) — from inference.auto_install_deps.
    auto_install_deps: bool,
    /// Read client IP from X-Forwarded-For instead of TCP peer.
    trust_proxy_headers: bool,
    /// Max simultaneous loaded models (0 = unlimited).
    max_loaded_models: u32,
    /// Reject /v1/models/load when estimated RAM exceeds available memory.
    load_ram_check: bool,
    /// Fallback inference defaults (snapshot at server start); `/v1/models/load`
    /// re-reads `~/.athenas/config.toml` on each request when possible.
    inference_defaults: athenas_core::InferenceConfig,
}

/// Resolve the real client IP for auth checks — X-Forwarded-For (first
/// entry) when `server.trust_proxy_headers` is enabled, else the TCP
/// peer address from ConnectInfo.
fn client_ip_from_req(
    headers: &HeaderMap,
    state: &AppState,
    addr: &std::net::SocketAddr,
) -> Option<std::net::IpAddr> {
    if state.trust_proxy_headers {
        if let Some(xff) = headers.get("x-forwarded-for").and_then(|v| v.to_str().ok()) {
            if let Some(first) = xff.split(',').next() {
                if let Ok(ip) = first.trim().parse() {
                    return Some(ip);
                }
            }
        }
    }
    Some(addr.ip())
}

/// Standard OpenAI-compatible JSON error response.
fn api_error(status: StatusCode, error_type: &str, message: impl Into<String>) -> Response {
    (
        status,
        Json(serde_json::json!({
            "error": {
                "message": message.into(),
                "type": error_type,
            }
        })),
    )
        .into_response()
}

/// Sanitize a client-supplied upload filename to a safe basename (no path traversal).
fn sanitize_upload_filename(raw: Option<&str>, fallback: &str) -> String {
    let Some(name) = raw else {
        return fallback.to_string();
    };
    let basename = name.rsplit(['/', '\\']).next().unwrap_or("");
    let trimmed = basename.trim();
    if trimmed.is_empty()
        || trimmed == "."
        || trimmed == ".."
        || trimmed.contains("..")
        || trimmed.contains('/')
        || trimmed.contains('\\')
        || trimmed.contains('\0')
    {
        return fallback.to_string();
    }
    trimmed.to_string()
}

/// Validate a slot checkpoint name (reject path traversal and separators).
fn is_valid_checkpoint_name(name: &str) -> bool {
    let trimmed = name.trim();
    !trimmed.is_empty()
        && trimmed != "."
        && trimmed != ".."
        && !trimmed.contains("..")
        && !trimmed.contains('/')
        && !trimmed.contains('\\')
        && !trimmed.contains('\0')
}

/// RAII guard that decrements `waiting_requests` when dropped, even if the
/// awaiting future is cancelled mid-wait.
struct WaitingGuard {
    waiting_requests: Arc<std::sync::atomic::AtomicU32>,
}

impl Drop for WaitingGuard {
    fn drop(&mut self) {
        use std::sync::atomic::Ordering;
        self.waiting_requests.fetch_sub(1, Ordering::Relaxed);
    }
}

/// RAII guard that decrements the active request counter when dropped.
/// Wraps an `OwnedSemaphorePermit` so the semaphore is also released.
struct PermitGuard {
    permit: tokio::sync::OwnedSemaphorePermit,
    active_requests: Arc<std::sync::atomic::AtomicU32>,
}

impl Drop for PermitGuard {
    fn drop(&mut self) {
        use std::sync::atomic::Ordering;
        self.active_requests.fetch_sub(1, Ordering::Relaxed);
    }
}

impl std::ops::Deref for PermitGuard {
    type Target = tokio::sync::OwnedSemaphorePermit;
    fn deref(&self) -> &Self::Target {
        &self.permit
    }
}

/// Acquire a semaphore permit with queue tracking.
/// Returns `Some((guard, queue_position))` on success, or `None` if the
/// semaphore is closed. When `queue_visibility` is enabled, the caller
/// should include `X-Queue-Position` and `X-Active-Requests` headers in
/// the response.
async fn acquire_with_tracking(state: &AppState) -> Option<(PermitGuard, u32)> {
    use std::sync::atomic::Ordering;

    // Try a non-blocking acquire first (fast path — no queue)
    if let Ok(permit) = state.semaphore.clone().try_acquire_owned() {
        state.active_requests.fetch_add(1, Ordering::Relaxed);
        let guard = PermitGuard {
            permit,
            active_requests: state.active_requests.clone(),
        };
        return Some((guard, 0));
    }

    // Slow path — we're going to wait. Track our position with an RAII guard.
    let queue_position = state.waiting_requests.fetch_add(1, Ordering::Relaxed) + 1;
    let _waiting = WaitingGuard {
        waiting_requests: state.waiting_requests.clone(),
    };

    let permit_result = state.semaphore.clone().acquire_owned().await;
    drop(_waiting);

    match permit_result {
        Ok(permit) => {
            state.active_requests.fetch_add(1, Ordering::Relaxed);
            let guard = PermitGuard {
                permit,
                active_requests: state.active_requests.clone(),
            };
            Some((guard, queue_position))
        }
        Err(_) => None,
    }
}

/// Max time a decision request may wait for `max_concurrent_requests` capacity.
/// Gateway timeouts are often ~30s; fail fast with 503 instead of hanging.
const SYSTEMONE_QUEUE_WAIT: Duration = Duration::from_secs(25);

enum QueueAcquireError {
    TimedOut,
    Closed,
}

async fn acquire_with_tracking_timeout(
    state: &AppState,
    max_wait: Duration,
) -> Result<(PermitGuard, u32), QueueAcquireError> {
    use std::sync::atomic::Ordering;

    if let Ok(permit) = state.semaphore.clone().try_acquire_owned() {
        state.active_requests.fetch_add(1, Ordering::Relaxed);
        let guard = PermitGuard {
            permit,
            active_requests: state.active_requests.clone(),
        };
        return Ok((guard, 0));
    }

    let queue_position = state.waiting_requests.fetch_add(1, Ordering::Relaxed) + 1;
    let _waiting = WaitingGuard {
        waiting_requests: state.waiting_requests.clone(),
    };
    let acquire_fut = state.semaphore.clone().acquire_owned();

    let res = tokio::time::timeout(max_wait, acquire_fut).await;
    drop(_waiting);

    match res {
        Ok(Ok(permit)) => {
            state.active_requests.fetch_add(1, Ordering::Relaxed);
            let guard = PermitGuard {
                permit,
                active_requests: state.active_requests.clone(),
            };
            Ok((guard, queue_position))
        }
        Ok(Err(_)) => Err(QueueAcquireError::Closed),
        Err(_) => Err(QueueAcquireError::TimedOut),
    }
}

/// Build response headers with queue information if visibility is enabled.
fn queue_headers(state: &AppState, queue_position: u32) -> Vec<(String, String)> {
    use std::sync::atomic::Ordering;

    if !state.queue_visibility {
        return Vec::new();
    }

    let active = state.active_requests.load(Ordering::Relaxed);
    let waiting = state.waiting_requests.load(Ordering::Relaxed);

    vec![
        ("X-Queue-Position".to_string(), queue_position.to_string()),
        ("X-Active-Requests".to_string(), active.to_string()),
        ("X-Waiting-Requests".to_string(), waiting.to_string()),
    ]
}

/// Attach queue visibility headers to a response.
fn with_queue_headers(state: &AppState, queue_position: u32, mut resp: Response) -> Response {
    let headers = queue_headers(state, queue_position);
    if headers.is_empty() {
        return resp;
    }
    let h = resp.headers_mut();
    for (k, v) in headers {
        if let Ok(name) = axum::http::HeaderName::from_bytes(k.as_bytes()) {
            if let Ok(val) = axum::http::HeaderValue::from_str(&v) {
                h.insert(name, val);
            }
        }
    }
    resp
}

#[allow(clippy::too_many_arguments)]
pub fn create_router(
    model_manager: SharedModelManager,
    metrics: SharedMetrics,
    semaphore: Arc<Semaphore>,
    rate_limiter: SharedRateLimiter,
    session_manager: SharedSessionManager,
    slot_manager: Option<Arc<SlotManager>>,
    api_key_manager: Option<SharedApiKeyManager>,
    model_router: Option<SharedModelRouter>,
    audit_logger: Option<SharedAuditLogger>,
    vector_store: Option<SharedVectorStore>,
    semantic_cache: Option<SharedSemanticCache>,
    config: &ServerConfig,
    inference: &athenas_core::InferenceConfig,
    auto_install_deps: bool,
) -> Router {
    let state = AppState {
        model_manager,
        session_manager,
        slot_manager,
        api_key_manager,
        model_router,
        audit_logger,
        vector_store,
        semantic_cache,
        metrics: metrics.clone(),
        semaphore,
        start_time: std::time::Instant::now(),
        waiting_requests: Arc::new(std::sync::atomic::AtomicU32::new(0)),
        active_requests: Arc::new(std::sync::atomic::AtomicU32::new(0)),
        queue_visibility: config.queue_visibility,
        auto_install_deps,
        trust_proxy_headers: config.trust_proxy_headers,
        max_loaded_models: config.max_loaded_models,
        load_ram_check: config.load_ram_check,
        inference_defaults: inference.clone(),
    };

    let mut router = Router::new()
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/completions", post(completions))
        .route("/v1/embeddings", post(embeddings))
        .route("/v1/systemone", post(systemone))
        .route("/v1/tokenize", post(tokenize))
        .route("/tokenize", post(tokenize))
        .route("/v1/responses", post(responses))
        .route("/v1/messages", post(anthropic_messages))
        .route("/v1/messages/count_tokens", post(anthropic_count_tokens))
        .route("/mcp", post(mcp_endpoint))
        .route("/v1/mcp", post(mcp_endpoint))
        .route("/v1/queue", get(queue_status))
        .route("/v1/models", get(list_models))
        .route("/v1/models/load", post(load_model_endpoint))
        .route("/v1/models/unload", post(unload_model_endpoint))
        .route("/v1/models/default", post(set_default_model_endpoint))
        .route(
            "/v1/models/:id/profile",
            get(get_model_profile_endpoint)
                .put(update_model_profile_endpoint)
                .delete(delete_model_profile_endpoint),
        )
        // Session management endpoints
        .route("/v1/sessions", post(create_session).get(list_sessions))
        .route("/v1/sessions/:id", get(get_session).delete(delete_session))
        .route("/v1/sessions/:id/messages", get(get_session_messages))
        .route("/v1/sessions/:id/system", post(set_session_system_prompt))
        .route("/v1/sessions/purge", post(purge_expired_sessions))
        // Slot management endpoints
        .route("/v1/slots", get(list_slots))
        .route("/v1/slots/:id/save", post(save_slot))
        .route("/v1/slots/:id/restore", post(restore_slot))
        .route("/v1/slots/:id/erase", post(erase_slot))
        .route("/v1/files", post(upload_file))
        .route("/v1/audio/transcriptions", post(transcribe_audio))
        // API Key management endpoints
        .route("/v1/keys", post(create_api_key).get(list_api_keys))
        .route("/v1/keys/:id", get(get_api_key).delete(delete_api_key))
        .route("/v1/keys/:id/revoke", post(revoke_api_key))
        .route("/v1/keys/:id/usage", get(get_api_key_usage))
        // Model routing endpoints
        .route("/v1/routing/aliases", post(create_alias).get(list_aliases))
        .route("/v1/routing/chains", post(create_chain).get(list_chains))
        .route("/v1/routing/health", get(routing_health))
        // Audit log endpoints
        .route("/v1/audit/logs", get(query_audit_logs))
        .route("/v1/audit/stats", get(audit_stats))
        // Vector store endpoints
        .route("/v1/vector/add", post(vs_add_document))
        .route("/v1/vector/add-batch", post(vs_add_batch))
        .route("/v1/vector/search", post(vs_search))
        .route("/v1/vector/documents", get(vs_list_documents))
        .route(
            "/v1/vector/documents/:id",
            get(vs_get_document).delete(vs_delete_document),
        )
        .route("/v1/vector/clear", post(vs_clear))
        .route("/v1/vector/stats", get(vs_stats))
        // Semantic cache endpoints
        .route("/v1/cache/stats", get(cache_stats))
        .route("/v1/cache/clear", post(cache_clear))
        .route("/v1/health", get(health))
        .route("/v1/ready", get(ready))
        .route("/health", get(health));

    if config.enable_metrics {
        router = router.route("/metrics", get(metrics_endpoint));
    }

    if config.cors_enabled {
        router = router.layer(CorsLayer::permissive());
    }

    if config.enable_compression {
        router = router.layer(CompressionLayer::new());
    }

    // IP filter (only if allowlist or denylist is configured)
    let has_ip_filter = !config.ip_allowlist.is_empty() || !config.ip_denylist.is_empty();
    if has_ip_filter {
        let ip_filter = IpFilterConfig::new(
            config.ip_allowlist.clone(),
            config.ip_denylist.clone(),
            config.trust_proxy_headers,
        );
        router = router.layer(from_fn_with_state(ip_filter, ip_filter_middleware));
    }

    router = router
        .layer(TimeoutLayer::with_status_code(
            StatusCode::REQUEST_TIMEOUT,
            Duration::from_secs(config.request_timeout_secs),
        ))
        .layer(RequestBodyLimitLayer::new(
            (config.max_body_size_mb as usize) * 1024 * 1024,
        ))
        .layer(from_fn(request_logging_middleware))
        .layer(from_fn_with_state(rate_limiter, rate_limit_middleware));

    if config.enable_metrics {
        router = router.layer(from_fn_with_state(metrics, metrics_middleware));
    }

    router = router
        .layer(from_fn(crate::trace_context::trace_context_middleware))
        .layer(tower_http::request_id::SetRequestIdLayer::x_request_id(
            tower_http::request_id::MakeRequestUuid,
        ));

    router.with_state(state)
}

/// Outcome of an admin-scoped authentication check.
enum AdminAuthResult {
    Allowed,
    Unauthorized,
    Forbidden,
}

impl AdminAuthResult {
    fn into_error_response(self) -> Option<Response> {
        match self {
            AdminAuthResult::Allowed => None,
            AdminAuthResult::Unauthorized => Some(api_error(
                StatusCode::UNAUTHORIZED,
                "authentication_error",
                "Invalid or missing API key",
            )),
            AdminAuthResult::Forbidden => Some(api_error(
                StatusCode::FORBIDDEN,
                "permission_error",
                "Admin privileges required for this operation",
            )),
        }
    }
}

/// Check admin-scoped auth for privileged management endpoints (API keys,
/// model load/unload/default, audit logs, cache clear/stats, vector store
/// admin, and routing mutations).
///
/// Allows access when:
/// - No key manager is configured, or no keys exist yet (bootstrap mode)
/// - Request comes from localhost (TUI admin)
/// - Bearer token belongs to an active key with `is_admin == true`
///
/// Valid non-admin API keys receive `AdminAuthResult::Forbidden` (403).
async fn check_auth_for_key_mgmt(
    headers: &HeaderMap,
    state: &AppState,
    client_ip: Option<std::net::IpAddr>,
) -> AdminAuthResult {
    let Some(ref mgr_arc) = state.api_key_manager else {
        return AdminAuthResult::Allowed;
    };

    // Localhost (TUI) can always perform admin operations
    if let Some(ip) = client_ip {
        if ip.is_loopback() {
            return AdminAuthResult::Allowed;
        }
    }

    let mgr = mgr_arc.lock().await;
    if mgr.is_empty() {
        return AdminAuthResult::Allowed;
    }

    let Some(ref token) = extract_bearer(headers) else {
        return AdminAuthResult::Unauthorized;
    };

    match mgr.validate(token) {
        Some(key) if key.is_admin => AdminAuthResult::Allowed,
        Some(_) => AdminAuthResult::Forbidden,
        None => AdminAuthResult::Unauthorized,
    }
}

/// Check auth for general authenticated endpoints (non-admin keys allowed).
/// Allows access without auth when:
/// - No keys are configured at all (bootstrap mode)
/// - Request comes from localhost (TUI admin)
///
/// Otherwise requires a valid multi-tenant key.
async fn check_auth_any(
    headers: &HeaderMap,
    state: &AppState,
    client_ip: Option<std::net::IpAddr>,
) -> bool {
    // If no key manager, allow all
    let Some(ref mgr_arc) = state.api_key_manager else {
        return true;
    };

    // Localhost (TUI) can always access
    if let Some(ip) = client_ip {
        if ip.is_loopback() {
            return true;
        }
    }

    let mgr = mgr_arc.lock().await;
    // If key manager has no keys, allow all (bootstrap mode)
    if mgr.is_empty() {
        return true;
    }

    // Check multi-tenant keys
    if let Some(ref token) = extract_bearer(headers) {
        if mgr.validate(token).is_some() {
            return true;
        }
    }

    false
}

/// Resolve the effective target model ID (handling router aliases and default
/// model fallback when `requested` is `None` or empty) BEFORE checking
/// `allowed_models`, preventing `allowed_models` bypass via omitted model or alias.
async fn resolve_effective_model_for_auth(
    state: &AppState,
    requested: Option<&str>,
) -> Option<String> {
    let requested = requested.unwrap_or("");
    let aliased = if !requested.is_empty() {
        if let Some(ref router_arc) = state.model_router {
            let router = router_arc.lock().await;
            router.resolve(requested)
        } else {
            requested.to_string()
        }
    } else {
        String::new()
    };

    let mgr = state.model_manager.lock().await;
    if aliased.is_empty() {
        mgr.default_id().map(|s| s.to_string())
    } else if mgr.get(Some(&aliased)).is_some() {
        Some(aliased)
    } else if let Some(resolved) = mgr.resolve_id(&aliased) {
        Some(resolved)
    } else {
        mgr.default_id().map(|s| s.to_string()).or(Some(aliased))
    }
}

/// Mask an API key for display: `sk-ath-…<last4>`.
/// The full secret is only returned once by POST /v1/keys (create).
fn mask_api_key(api_key: &str) -> String {
    let last4: String = api_key
        .chars()
        .rev()
        .take(4)
        .collect::<String>()
        .chars()
        .rev()
        .collect();
    if api_key.starts_with("sk-ath-") {
        format!("sk-ath-…{}", last4)
    } else {
        format!("…{}", last4)
    }
}

/// Extract the API key from `Authorization: Bearer <key>` or Anthropic's `x-api-key` header.
fn extract_bearer(headers: &HeaderMap) -> Option<String> {
    if let Some(auth) = headers.get("authorization") {
        if let Ok(auth_str) = auth.to_str() {
            if let Some(token) = auth_str.strip_prefix("Bearer ") {
                return Some(token.to_string());
            }
        }
    }
    if let Some(api_key) = headers.get("x-api-key") {
        if let Ok(key_str) = api_key.to_str() {
            let trimmed = key_str.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
    }
    None
}

/// Full authentication check: validates against the multi-tenant ApiKeyManager.
/// Returns an AuthResult indicating the outcome.
async fn check_auth_full(headers: &HeaderMap, state: &AppState, model: Option<&str>) -> AuthResult {
    // If no key manager, allow all
    if state.api_key_manager.is_none() {
        return AuthResult::NoAuthRequired;
    }

    // If key manager has no keys, allow all (bootstrap mode)
    if let Some(ref mgr_arc) = state.api_key_manager {
        let mgr = mgr_arc.lock().await;
        if mgr.is_empty() {
            return AuthResult::NoAuthRequired;
        }
    }

    let token = match extract_bearer(headers) {
        Some(t) => t,
        None => return AuthResult::Unauthorized,
    };

    // Check API key manager
    if let Some(ref mgr_arc) = state.api_key_manager {
        let mut mgr = mgr_arc.lock().await;
        let key = match mgr.validate(&token) {
            Some(k) => k.clone(),
            None => return AuthResult::Unauthorized,
        };

        // Check model access
        if let Some(model) = model {
            if !mgr.check_model_access(&key, model) {
                return AuthResult::Forbidden;
            }
        }

        // Check rate limit
        if !mgr.check_rate_limit(&key) {
            return AuthResult::RateLimited;
        }

        // Check token quota
        if !mgr.check_token_quota(&key) {
            return AuthResult::QuotaExceeded;
        }

        return AuthResult::Allowed {
            key_id: key.key_id.clone(),
            key_name: key.name.clone(),
        };
    }

    AuthResult::Unauthorized
}

async fn health(State(state): State<AppState>) -> impl IntoResponse {
    let uptime = state.start_time.elapsed().as_secs();
    // Extract backend Arc and metadata under a short lock, then drop the lock
    // BEFORE awaiting backend.health_check() so other requests are never blocked.
    let (models, models_loaded, default_model, backend_opt) = {
        let mgr = state.model_manager.lock().await;
        let models = mgr.list();
        let count = mgr.count();
        let default_model = mgr.default_id().map(|s| s.to_string());
        let backend_opt = if mgr.has_models() {
            mgr.get(None)
        } else {
            None
        };
        (models, count, default_model, backend_opt)
    };

    // Check if the backend is actually responsive by doing a quick
    // health check on the underlying llama-server. This detects cases
    // where the axum server is alive but the backend is deadlocked.
    let backend_healthy = match backend_opt {
        Some(backend) => backend.health_check().await.unwrap_or(false),
        None => true,
    };

    let status = if backend_healthy { "ok" } else { "degraded" };

    let mut json = serde_json::json!({
        "status": status,
        "version": env!("CARGO_PKG_VERSION"),
        "uptime_seconds": uptime,
        "models_loaded": models_loaded,
        "default_model": default_model,
        "backend_healthy": backend_healthy,
    });

    if !backend_healthy {
        json["warning"] = serde_json::json!(
            "Backend is not responding. The inference server may be deadlocked or out of memory."
        );
    }

    if !models.is_empty() {
        json["models"] = serde_json::json!(models
            .iter()
            .map(|m| serde_json::json!({
                "id": m.id,
                "name": m.model_info.name,
                "context_size": m.model_info.context_size,
                "gpu_layers": m.model_info.gpu_layers,
                "backend": m.backend_name,
            }))
            .collect::<Vec<_>>());
    }

    Json(json)
}

/// Queue status endpoint — returns current queue depth and active requests.
/// Useful for monitoring and autoscaling decisions.
async fn queue_status(State(state): State<AppState>) -> impl IntoResponse {
    use std::sync::atomic::Ordering;

    let active = state.active_requests.load(Ordering::Relaxed);
    let waiting = state.waiting_requests.load(Ordering::Relaxed);
    let max_concurrent = state.semaphore.available_permits();

    Json(serde_json::json!({
        "active_requests": active,
        "waiting_requests": waiting,
        "available_permits": max_concurrent,
        "queue_visibility_enabled": state.queue_visibility,
    }))
}

async fn ready(State(state): State<AppState>) -> Response {
    let mgr = state.model_manager.lock().await;
    if mgr.has_models() {
        Json(serde_json::json!({"status": "ready", "models_loaded": mgr.count()})).into_response()
    } else {
        (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(serde_json::json!({"status": "not_ready", "reason": "no model loaded"})),
        )
            .into_response()
    }
}

async fn metrics_endpoint() -> impl IntoResponse {
    let body = crate::metrics::Metrics::render();
    (
        StatusCode::OK,
        [("content-type", "text/plain; version=0.0.4; charset=utf-8")],
        body,
    )
}

async fn list_models(
    State(state): State<AppState>,
    headers: HeaderMap,
    ConnectInfo(addr): ConnectInfo<std::net::SocketAddr>,
) -> Response {
    if !check_auth_any(
        &headers,
        &state,
        client_ip_from_req(&headers, &state, &addr),
    )
    .await
    {
        return StatusCode::UNAUTHORIZED.into_response();
    }

    let mgr = state.model_manager.lock().await;
    let models = mgr.list();
    let default_id = mgr.default_id().map(|s| s.to_string());
    let data: Vec<_> = models
        .iter()
        .map(|m| {
            serde_json::json!({
                "id": m.id,
                "object": "model",
                "created": chrono::Utc::now().timestamp(),
                "owned_by": "athenas-studio",
                "backend": m.backend_name,
                "model_name": m.model_info.name,
                "context_size": m.model_info.context_size,
                "gpu_layers": m.model_info.gpu_layers,
                "is_default": default_id.as_deref() == Some(&m.id),
            })
        })
        .collect();

    Json(serde_json::json!({
        "object": "list",
        "data": data
    }))
    .into_response()
}

#[derive(Debug, Deserialize)]
struct ChatCompletionRequest {
    model: Option<String>,
    messages: Vec<ChatCompletionMessage>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    max_tokens: Option<u32>,
    max_completion_tokens: Option<u32>,
    stream: Option<bool>,
    #[serde(default)]
    #[allow(dead_code)]
    stream_options: Option<StreamOptions>,
    stop: Option<serde_json::Value>,
    seed: Option<u64>,
    /// Optional session ID for server-side conversation history.
    /// If provided, the server will prepend stored history to the messages.
    session_id: Option<String>,
    /// If true and session_id is provided, append the new messages to the session.
    #[serde(default = "default_true")]
    append_to_session: bool,
    /// If true and session_id is provided, save the assistant response to the session.
    #[serde(default = "default_true")]
    save_response: bool,
    /// Tools/functions for function calling (OpenAI format)
    tools: Option<serde_json::Value>,
    /// Tool choice: "auto", "none", "required", or specific tool object
    tool_choice: Option<serde_json::Value>,
    /// JSON mode / structured output: {"type": "json_object"} or {"type": "json_schema", ...}
    response_format: Option<serde_json::Value>,
    /// GBNF grammar string for grammar-constrained generation
    grammar: Option<String>,
    /// Optional per-request reasoning effort ("none", "minimal", "low", "medium", "high")
    reasoning_effort: Option<String>,
    min_p: Option<f32>,
    top_k: Option<u32>,
    repeat_penalty: Option<f32>,
    presence_penalty: Option<f32>,
    frequency_penalty: Option<f32>,
}

#[derive(Debug, Default, Deserialize)]
struct StreamOptions {
    #[serde(default)]
    #[allow(dead_code)]
    include_usage: bool,
}

fn default_true() -> bool {
    true
}

fn default_empty_content() -> MessageContent {
    MessageContent::Text(String::new())
}

#[derive(Debug, Deserialize, Serialize)]
struct ChatCompletionMessage {
    role: String,
    #[serde(
        default = "default_empty_content",
        deserialize_with = "deserialize_content"
    )]
    content: MessageContent,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    tool_calls: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    tool_call_id: Option<String>,
}

/// Deserialize content that can be either a string or an array of content parts
fn deserialize_content<'de, D>(deserializer: D) -> Result<MessageContent, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let value = serde_json::Value::deserialize(deserializer)?;
    if value.is_string() {
        Ok(MessageContent::Text(
            value.as_str().unwrap_or("").to_string(),
        ))
    } else if value.is_array() {
        let parts: Vec<ContentPart> =
            serde_json::from_value(value).map_err(serde::de::Error::custom)?;
        Ok(MessageContent::Parts(parts))
    } else {
        Ok(MessageContent::Text(String::new()))
    }
}

#[tracing::instrument(skip_all, fields(endpoint = "/v1/chat/completions"))]
async fn chat_completions(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<ChatCompletionRequest>,
) -> Response {
    let effective_model_for_auth =
        resolve_effective_model_for_auth(&state, req.model.as_deref()).await;
    let auth_key_id: Option<String> =
        match check_auth_full(&headers, &state, effective_model_for_auth.as_deref()).await {
            AuthResult::NoAuthRequired => None,
            AuthResult::Allowed { key_id, .. } => Some(key_id),
            AuthResult::Unauthorized => {
                return api_error(
                    StatusCode::UNAUTHORIZED,
                    "authentication_error",
                    "Invalid or missing API key",
                );
            }
            AuthResult::RateLimited => {
                return api_error(
                    StatusCode::TOO_MANY_REQUESTS,
                    "rate_limit_error",
                    "Rate limit exceeded for this API key",
                );
            }
            AuthResult::QuotaExceeded => {
                return api_error(
                    StatusCode::TOO_MANY_REQUESTS,
                    "rate_limit_error",
                    "Daily token quota exceeded",
                );
            }
            AuthResult::Forbidden => {
                return api_error(
                    StatusCode::FORBIDDEN,
                    "permission_error",
                    "This API key is not allowed to use the requested model",
                );
            }
        };

    let (_permit, queue_pos) = match acquire_with_tracking(&state).await {
        Some((permit, pos)) => (permit, pos),
        None => {
            return api_error(
                StatusCode::SERVICE_UNAVAILABLE,
                "server_error",
                "Server is shutting down or unavailable",
            );
        }
    };

    // ─── Semantic cache: check for a hit before inference ───
    // Only cache non-streaming requests (streaming cache is complex)
    let is_streaming = req.stream.unwrap_or(false);
    let cache_enabled = state
        .semantic_cache
        .as_ref()
        .map(|c| c.try_lock().map(|c| c.is_enabled()).unwrap_or(false))
        .unwrap_or(false);

    // Save cache-relevant fields before req is moved into chat_req
    let cache_model = req.model.clone();
    let cache_model_key = effective_model_for_auth
        .clone()
        .or_else(|| cache_model.clone())
        .unwrap_or_default();
    let cache_system_hash = if cache_enabled && !is_streaming {
        let sys_text: String = req
            .messages
            .iter()
            .filter(|m| m.role == "system")
            .map(|m| m.content.as_text())
            .collect::<Vec<_>>()
            .join("\n");
        crate::semantic_cache::hash_system_prompt(&sys_text)
    } else {
        0
    };
    let cache_user_msg: String = if cache_enabled && !is_streaming {
        req.messages
            .iter()
            .rev()
            .find(|m| m.role == "user")
            .map(|m| m.content.as_text().to_string())
            .unwrap_or_default()
    } else {
        String::new()
    };

    let mut cached_query_embedding: Option<Vec<f32>> = None;

    if cache_enabled && !is_streaming && !cache_user_msg.is_empty() {
        // Generate embedding for the query (computed once and reused on cache miss)
        let mgr = state.model_manager.lock().await;
        let backend_opt = mgr.get(cache_model.as_deref());
        drop(mgr);

        if let Some(backend) = backend_opt {
            let embed_req = EmbeddingRequest {
                model: cache_model.clone().unwrap_or_default(),
                input: athenas_inference::types::EmbeddingInput::Single(cache_user_msg.clone()),
                encoding_format: "float".to_string(),
            };

            if let Ok(embed_resp) = backend.embeddings(embed_req).await {
                if let Some(embed_data) = embed_resp.data.first() {
                    let query_embedding = embed_data.embedding.clone();

                    // Check cache (scoped by model, system prompt hash, and tenant/key_id)
                    if let Some(ref cache_arc) = state.semantic_cache {
                        let mut cache = cache_arc.lock().await;
                        if let Some(cached) = cache.lookup(
                            &query_embedding,
                            &cache_model_key,
                            cache_system_hash,
                            auth_key_id.as_deref(),
                        ) {
                            tracing::info!(
                                "Semantic cache HIT for chat completion, tokens_saved={}",
                                cached.tokens_saved
                            );

                            // Record audit
                            record_audit(
                                &state,
                                AuditParams {
                                    endpoint: "/v1/chat/completions",
                                    method: "POST",
                                    status: 200,
                                    model: &cached.model,
                                    tokens_prompt: 0,
                                    tokens_generated: 0,
                                    error: None,
                                },
                            )
                            .await;

                            let cached_json: serde_json::Value =
                                serde_json::from_str(&cached.response_json)
                                    .unwrap_or(serde_json::Value::Null);

                            let mut resp = with_queue_headers(
                                &state,
                                queue_pos,
                                Json(cached_json).into_response(),
                            );
                            resp.headers_mut().insert("X-Cache", "HIT".parse().unwrap());
                            return resp;
                        }
                    }

                    // Reuse this embedding on cache miss instead of computing it twice
                    cached_query_embedding = Some(query_embedding);
                }
            }
        }
    }

    let new_messages: Vec<ChatMessage> = req
        .messages
        .iter()
        .map(|m| {
            let role = match m.role.as_str() {
                "system" => Role::System,
                "assistant" => Role::Assistant,
                "tool" => Role::Tool,
                _ => Role::User,
            };
            ChatMessage {
                role,
                content: m.content.clone(),
                name: m.name.clone(),
                tool_calls: m.tool_calls.clone(),
                tool_call_id: m.tool_call_id.clone(),
            }
        })
        .collect();

    // If session_id is provided, build messages from session history + new messages
    let (messages, session_id) = if let Some(ref sid) = req.session_id {
        let mut sm = state.session_manager.lock().await;
        // Auto-create session if it doesn't exist
        if sm.get(sid).is_none() {
            sm.create(Some(sid.clone()));
        }
        let session = sm.get(sid).unwrap();
        let built = session.build_messages(&new_messages);
        drop(sm);
        (built, Some(sid.clone()))
    } else {
        (new_messages.clone(), None)
    };

    let stop = match req.stop {
        Some(serde_json::Value::String(s)) => Some(vec![s]),
        Some(serde_json::Value::Array(arr)) => Some(
            arr.iter()
                .filter_map(|v| v.as_str().map(|s| s.to_string()))
                .collect(),
        ),
        _ => None,
    };

    let chat_req = ChatRequest {
        model: req.model.unwrap_or_default(),
        messages,
        temperature: req.temperature,
        top_p: req.top_p,
        max_tokens: req.max_tokens.or(req.max_completion_tokens),
        stream: req.stream.unwrap_or(false),
        stop,
        seed: req.seed,
        tools: req.tools.clone(),
        tool_choice: req.tool_choice.clone(),
        response_format: req.response_format.clone(),
        grammar: req.grammar.clone(),
        reasoning_effort: req.reasoning_effort.clone(),
        min_p: req.min_p,
        top_k: req.top_k,
        repeat_penalty: req.repeat_penalty,
        presence_penalty: req.presence_penalty,
        frequency_penalty: req.frequency_penalty,
    };

    let model_id = chat_req.model.clone();

    // Determine the model sequence (primary + fallbacks) using the router
    let model_sequence = if let Some(ref router_arc) = state.model_router {
        let router = router_arc.lock().await;
        router.get_model_sequence(&model_id)
    } else {
        vec![model_id.clone()]
    };

    // Resolve a backend Arc under a SHORT lock, then release it so inference
    // never blocks other requests on the model manager mutex.
    //
    // Two passes: first respect the router's circuit breaker, then (to avoid
    // spurious 404s while a loaded model is in cooldown) retry ignoring it.
    let (backend, resolved_model_id, _tried_models) = {
        let mgr = state.model_manager.lock().await;

        let mut backend: Option<Arc<dyn Backend>> = None;
        let mut resolved = String::new();
        let mut tried = Vec::new();

        for ignore_health in [false, true] {
            for mid in &model_sequence {
                if !ignore_health {
                    tried.push(mid.clone());
                    if let Some(ref router_arc) = state.model_router {
                        let router = router_arc.lock().await;
                        if !router.is_healthy(mid) {
                            tracing::warn!("Model '{}' in cooldown, trying fallbacks", mid);
                            continue;
                        }
                    }
                }
                if let Some(b) = mgr.get(Some(mid.as_str())) {
                    backend = Some(b);
                    resolved = mid.clone();
                    break;
                }
            }
            if backend.is_some() {
                break;
            }
        }

        // If the explicitly requested model doesn't exist, serve the default
        // model instead of returning 404 (OpenAI clients often send arbitrary
        // model names; a loaded default model should answer).
        if backend.is_none() {
            if let Some(b) = mgr.get(None) {
                if let Some(def_id) = mgr.default_id() {
                    if !model_id.is_empty() {
                        tracing::warn!(
                            "Requested model '{}' not loaded; serving default '{}'",
                            model_id,
                            def_id
                        );
                    }
                    resolved = def_id.to_string();
                }
                backend = Some(b);
            }
        }

        match backend {
            Some(b) => (b, resolved, tried),
            None => {
                let available: Vec<_> = mgr.list().iter().map(|m| m.id.clone()).collect();
                return api_error(
                    StatusCode::NOT_FOUND,
                    "invalid_request_error",
                    format!(
                        "No model loaded. Tried: {:?}. Available models: {:?}",
                        tried, available
                    ),
                );
            }
        }
    };
    // model_manager lock is now released — inference below runs lock-free.
    let backend = maybe_recover_backend(&state, &resolved_model_id, backend).await;

    // Apply per-model profile defaults (hot-editable temperature, top_p, min_p,
    // repeat_penalty, max_tokens, system_prompt) for any omitted request fields.
    let mut chat_req = chat_req;
    {
        let profile = {
            let mgr = state.model_manager.lock().await;
            mgr.get_profile(&resolved_model_id)
        };
        let eff = profile.resolve(&state.inference_defaults);
        apply_model_profile_to_chat_request(&mut chat_req, &eff);
    }

    let public_model = public_model_name(
        &model_id,
        &resolved_model_id,
        backend.model_info().map(|i| i.name.clone()),
    );

    if chat_req.stream {
        let (tx, rx) = tokio::sync::mpsc::channel::<StreamChunk>(100);
        let model_name = public_model.clone();
        let stream_id = format!("chatcmpl-{}", uuid::Uuid::new_v4());
        let created = chrono::Utc::now().timestamp();

        // Append new messages to session at stream start
        if let Some(ref sid) = session_id {
            if req.append_to_session {
                let mut sm = state.session_manager.lock().await;
                if let Some(session) = sm.get_mut(sid) {
                    for msg in &new_messages {
                        session.append(msg.clone());
                    }
                }
            }
        }

        let metrics = state.metrics.clone();
        let session_mgr_clone = state.session_manager.clone();
        let session_id_clone = session_id.clone();
        let should_save_response = req.save_response;
        let api_key_mgr_clone = state.api_key_manager.clone();
        let auth_key_id_clone = auth_key_id.clone();
        // Spawn the inference on the resolved backend Arc — no manager lock is
        // held while streaming, so other requests are never blocked.
        tokio::spawn(async move {
            let tx_err = tx.clone();
            if let Err(e) = backend.chat_stream(chat_req, tx).await {
                tracing::error!("Stream error: {}", e);
                let _ = tx_err
                    .send(StreamChunk {
                        done: true,
                        error: Some(e.to_string()),
                        ..Default::default()
                    })
                    .await;
            }
        });

        let stream = async_stream::stream! {
            // Keep semaphore permit & active_requests count alive until stream completes
            let _permit = _permit;
            let mut rx = rx;
            let mut full_text = String::new();
            let mut first_chunk = true;
            while let Some(chunk) = rx.recv().await {
                if let Some(ref err_msg) = chunk.error {
                    let err_json = serde_json::json!({
                        "error": {
                            "message": err_msg,
                            "type": "server_error",
                        }
                    });
                    yield Ok::<Event, std::convert::Infallible>(
                        Event::default().data(err_json.to_string())
                    );
                    yield Ok(Event::default().data("[DONE]"));
                    break;
                }
                if chunk.done {
                    if let Some(stats) = &chunk.stats {
                        metrics.record_tokens(&model_name, stats.tokens_prompt, stats.tokens_generated);

                        // Record token usage for API key
                        if let Some(ref key_id) = auth_key_id_clone {
                            if let Some(ref mgr_arc) = api_key_mgr_clone {
                                let mut mgr = mgr_arc.lock().await;
                                if let Some(key) = mgr.get_key(key_id).cloned() {
                                    mgr.record_usage(&key, stats.tokens_prompt as u64, stats.tokens_generated as u64);
                                }
                            }
                        }
                    }

                    // Save assistant response to session
                    if should_save_response {
                        if let Some(ref sid) = session_id_clone {
                            let mut sm = session_mgr_clone.lock().await;
                            if let Some(session) = sm.get_mut(sid) {
                                session.append(ChatMessage::assistant(full_text.clone()));
                            }
                        }
                    }

                    let finish_reason = chunk
                        .finish_reason
                        .clone()
                        .unwrap_or_else(|| "stop".to_string());
                    let mut choice = serde_json::json!({
                        "index": 0,
                        "delta": {},
                        "finish_reason": finish_reason,
                    });
                    if let Some(ref sr) = chunk.stop_reason {
                        choice["stop_reason"] = serde_json::Value::String(sr.clone());
                    }
                    let mut json = serde_json::json!({
                        "id": stream_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [choice],
                    });
                    if let Some(stats) = &chunk.stats {
                        json["usage"] = serde_json::json!({
                            "prompt_tokens": stats.tokens_prompt,
                            "completion_tokens": stats.tokens_generated,
                            "total_tokens": stats.tokens_prompt + stats.tokens_generated,
                        });
                    }
                    yield Ok::<Event, std::convert::Infallible>(
                        Event::default().data(json.to_string())
                    );
                    yield Ok(Event::default().data("[DONE]"));
                    break;
                }
                if !chunk.is_reasoning && !chunk.text.is_empty() {
                    full_text.push_str(&chunk.text);
                }
                let Some(delta) = build_chat_stream_delta(&chunk, &mut first_chunk) else {
                    continue;
                };
                let json = serde_json::json!({
                    "id": stream_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [{
                        "index": 0,
                        "delta": delta,
                        "finish_reason": null,
                    }],
                });
                yield Ok::<Event, std::convert::Infallible>(
                    Event::default().data(json.to_string())
                );
            }
        };

        Sse::new(stream)
            .keep_alive(KeepAlive::default())
            .into_response()
    } else {
        match backend.chat(chat_req.clone()).await {
            Ok(resp) => {
                state.metrics.record_tokens(
                    &resp.model,
                    resp.stats.tokens_prompt,
                    resp.stats.tokens_generated,
                );

                // Record token usage for API key
                if let Some(ref key_id) = auth_key_id {
                    if let Some(ref mgr_arc) = state.api_key_manager {
                        let mut mgr = mgr_arc.lock().await;
                        if let Some(key) = mgr.get_key(key_id).cloned() {
                            mgr.record_usage(
                                &key,
                                resp.stats.tokens_prompt as u64,
                                resp.stats.tokens_generated as u64,
                            );
                        }
                    }
                }

                // Record audit entry
                record_audit(
                    &state,
                    AuditParams {
                        endpoint: "/v1/chat/completions",
                        method: "POST",
                        status: 200,
                        model: &resp.model,
                        tokens_prompt: resp.stats.tokens_prompt as u64,
                        tokens_generated: resp.stats.tokens_generated as u64,
                        error: None,
                    },
                )
                .await;

                // Save messages to session if session_id was provided
                if let Some(ref sid) = session_id {
                    if req.append_to_session {
                        let mut sm = state.session_manager.lock().await;
                        if let Some(session) = sm.get_mut(sid) {
                            for msg in &new_messages {
                                session.append(msg.clone());
                            }
                        }
                    }
                    if req.save_response {
                        let mut sm = state.session_manager.lock().await;
                        if let Some(session) = sm.get_mut(sid) {
                            session.append(resp.message.clone());
                        }
                    }
                }

                let mut message_json = serde_json::json!({
                    "role": "assistant",
                    "content": resp.message.content.as_text(),
                });
                if let Some(ref reasoning) = resp.reasoning_content {
                    if !reasoning.is_empty() {
                        message_json["reasoning_content"] =
                            serde_json::Value::String(reasoning.clone());
                    }
                }
                if let Some(ref tool_calls) = resp.tool_calls {
                    message_json["tool_calls"] =
                        serde_json::to_value(tool_calls).unwrap_or(serde_json::Value::Null);
                    // If there are tool calls, content is typically null
                    if !resp.message.content.as_text().is_empty() {
                        // keep content if present
                    } else {
                        message_json["content"] = serde_json::Value::Null;
                    }
                }

                let finish_reason = resp.finish_reason.unwrap_or_else(|| {
                    if resp.tool_calls.is_some() {
                        "tool_calls".to_string()
                    } else {
                        "stop".to_string()
                    }
                });

                let mut choice = serde_json::json!({
                    "index": 0,
                    "message": message_json,
                    "finish_reason": finish_reason,
                });
                if let Some(ref sr) = resp.stop_reason {
                    choice["stop_reason"] = serde_json::Value::String(sr.clone());
                }

                let json = serde_json::json!({
                    "id": format!("chatcmpl-{}", uuid::Uuid::new_v4()),
                    "object": "chat.completion",
                    "created": chrono::Utc::now().timestamp(),
                    "model": public_model,
                    "choices": [choice],
                    "usage": {
                        "prompt_tokens": resp.stats.tokens_prompt,
                        "completion_tokens": resp.stats.tokens_generated,
                        "total_tokens": resp.stats.tokens_prompt + resp.stats.tokens_generated,
                    },
                });

                // ─── Semantic cache: store the response (reusing the query embedding) ───
                if let Some(query_embedding) = cached_query_embedding {
                    if let Some(ref cache_arc) = state.semantic_cache {
                        let tokens_saved =
                            (resp.stats.tokens_prompt + resp.stats.tokens_generated) as u64;
                        let response_json = serde_json::to_string(&json).unwrap_or_default();
                        let mut cache = cache_arc.lock().await;
                        cache.insert(
                            cache_user_msg.clone(),
                            query_embedding,
                            response_json,
                            cache_model_key.clone(),
                            cache_system_hash,
                            auth_key_id.clone(),
                            tokens_saved,
                        );
                    }
                }

                let mut http_resp =
                    with_queue_headers(&state, queue_pos, Json(json).into_response());
                http_resp
                    .headers_mut()
                    .insert("X-Cache", "MISS".parse().unwrap());
                http_resp
            }
            Err(e) => {
                tracing::error!(
                    "Chat completion error with model '{}': {}",
                    resolved_model_id,
                    e
                );

                // Record failure in router
                if let Some(ref router_arc) = state.model_router {
                    let mut router = router_arc.lock().await;
                    router.record_failure(&resolved_model_id);
                }

                state
                    .metrics
                    .errors_total
                    .with_label_values(&["/v1/chat/completions", "inference"])
                    .inc();

                // Try fallback models
                let fallback_idx = model_sequence
                    .iter()
                    .position(|m| m == &resolved_model_id)
                    .map(|i| i + 1)
                    .unwrap_or(model_sequence.len());

                for next_model in &model_sequence[fallback_idx..] {
                    // Enforce allowed_models on fallback models too
                    if let Some(ref key_id) = auth_key_id {
                        if let Some(ref mgr_arc) = state.api_key_manager {
                            let mgr = mgr_arc.lock().await;
                            if let Some(key) = mgr.get_key(key_id) {
                                if !mgr.check_model_access(key, next_model) {
                                    continue;
                                }
                            }
                        }
                    }
                    tracing::info!("Attempting fallback model: {}", next_model);
                    if let Some(ref router_arc) = state.model_router {
                        let router = router_arc.lock().await;
                        if !router.is_healthy(next_model) {
                            continue;
                        }
                    }
                    let next_backend = {
                        let mgr = state.model_manager.lock().await;
                        mgr.get(Some(next_model.as_str()))
                    };
                    if let Some(next_b) = next_backend {
                        let mut fb_req = chat_req.clone();
                        fb_req.model = next_model.clone();
                        match next_b.chat(fb_req).await {
                            Ok(resp) => {
                                if let Some(ref router_arc) = state.model_router {
                                    let mut router = router_arc.lock().await;
                                    router.record_success(next_model);
                                }
                                state.metrics.record_tokens(
                                    &resp.model,
                                    resp.stats.tokens_prompt,
                                    resp.stats.tokens_generated,
                                );
                                tracing::info!("Fallback model '{}' succeeded", next_model);

                                record_audit(
                                    &state,
                                    AuditParams {
                                        endpoint: "/v1/chat/completions",
                                        method: "POST",
                                        status: 200,
                                        model: &resp.model,
                                        tokens_prompt: resp.stats.tokens_prompt as u64,
                                        tokens_generated: resp.stats.tokens_generated as u64,
                                        error: Some(&format!(
                                            "fallback from {}",
                                            resolved_model_id
                                        )),
                                    },
                                )
                                .await;

                                let mut message_json = serde_json::json!({
                                    "role": "assistant",
                                    "content": resp.message.content.as_text(),
                                });
                                if let Some(ref reasoning) = resp.reasoning_content {
                                    if !reasoning.is_empty() {
                                        message_json["reasoning_content"] =
                                            serde_json::Value::String(reasoning.clone());
                                    }
                                }
                                if let Some(ref tool_calls) = resp.tool_calls {
                                    message_json["tool_calls"] = serde_json::to_value(tool_calls)
                                        .unwrap_or(serde_json::Value::Null);
                                }
                                let finish_reason = resp.finish_reason.unwrap_or_else(|| {
                                    if resp.tool_calls.is_some() {
                                        "tool_calls".to_string()
                                    } else {
                                        "stop".to_string()
                                    }
                                });
                                let fallback_public_model =
                                    public_model_name("", next_model, Some(resp.model.clone()));
                                let mut choice = serde_json::json!({
                                    "index": 0,
                                    "message": message_json,
                                    "finish_reason": finish_reason,
                                });
                                if let Some(ref sr) = resp.stop_reason {
                                    choice["stop_reason"] = serde_json::Value::String(sr.clone());
                                }

                                let json = serde_json::json!({
                                    "id": format!("chatcmpl-{}", uuid::Uuid::new_v4()),
                                    "object": "chat.completion",
                                    "created": chrono::Utc::now().timestamp(),
                                    "model": fallback_public_model,
                                    "choices": [choice],
                                    "usage": {
                                        "prompt_tokens": resp.stats.tokens_prompt,
                                        "completion_tokens": resp.stats.tokens_generated,
                                        "total_tokens": resp.stats.tokens_prompt + resp.stats.tokens_generated,
                                    },
                                });
                                return Json(json).into_response();
                            }
                            Err(fe) => {
                                tracing::error!(
                                    "Fallback model '{}' also failed: {}",
                                    next_model,
                                    fe
                                );
                                if let Some(ref router_arc) = state.model_router {
                                    let mut router = router_arc.lock().await;
                                    router.record_failure(next_model);
                                }
                            }
                        }
                    }
                }

                api_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "server_error",
                    format!("All models in chain failed. Primary error: {}", e),
                )
            }
        }
    }
}

#[derive(Debug, Deserialize)]
struct CompletionRequestBody {
    model: Option<String>,
    prompt: String,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<u32>,
    max_tokens: Option<u32>,
    stream: Option<bool>,
    #[serde(default)]
    #[allow(dead_code)]
    stream_options: Option<StreamOptions>,
    stop: Option<serde_json::Value>,
    seed: Option<u64>,
    /// GBNF grammar string for grammar-constrained generation
    grammar: Option<String>,
    /// JSON mode / structured output
    response_format: Option<serde_json::Value>,
}

#[tracing::instrument(skip_all, fields(endpoint = "/v1/completions"))]
async fn completions(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<CompletionRequestBody>,
) -> Response {
    let effective_model_for_auth =
        resolve_effective_model_for_auth(&state, req.model.as_deref()).await;
    let auth_key_id: Option<String> =
        match check_auth_full(&headers, &state, effective_model_for_auth.as_deref()).await {
            AuthResult::NoAuthRequired => None,
            AuthResult::Allowed { key_id, .. } => Some(key_id),
            AuthResult::Unauthorized => {
                return api_error(
                    StatusCode::UNAUTHORIZED,
                    "authentication_error",
                    "Invalid or missing API key",
                );
            }
            AuthResult::RateLimited => {
                return api_error(
                    StatusCode::TOO_MANY_REQUESTS,
                    "rate_limit_error",
                    "Rate limit exceeded",
                );
            }
            AuthResult::QuotaExceeded => {
                return api_error(
                    StatusCode::TOO_MANY_REQUESTS,
                    "rate_limit_error",
                    "Daily token quota exceeded",
                );
            }
            AuthResult::Forbidden => {
                return api_error(
                    StatusCode::FORBIDDEN,
                    "permission_error",
                    "Model not allowed for this API key",
                );
            }
        };

    let (_permit, queue_pos) = match acquire_with_tracking(&state).await {
        Some((permit, pos)) => (permit, pos),
        None => return StatusCode::SERVICE_UNAVAILABLE.into_response(),
    };

    let stop = match req.stop {
        Some(serde_json::Value::String(s)) => Some(vec![s]),
        Some(serde_json::Value::Array(arr)) => Some(
            arr.iter()
                .filter_map(|v| v.as_str().map(|s| s.to_string()))
                .collect(),
        ),
        _ => None,
    };

    let comp_req = CompletionRequest {
        model: req.model.unwrap_or_default(),
        prompt: req.prompt,
        temperature: req.temperature,
        top_p: req.top_p,
        top_k: req.top_k,
        max_tokens: req.max_tokens,
        stream: req.stream.unwrap_or(false),
        stop,
        seed: req.seed,
        grammar: req.grammar.clone(),
        response_format: req.response_format.clone(),
    };

    let model_id = comp_req.model.clone();

    // Resolve backend Arc under a SHORT lock, then release it so inference
    // never blocks other requests on the model manager mutex.
    let (backend, resolved_model_id) = {
        let mgr = state.model_manager.lock().await;

        // Try the requested model first, then fall back to the default.
        let backend = mgr.get(Some(model_id.as_str())).or_else(|| mgr.get(None));

        match backend {
            Some(b) => {
                let resolved = loaded_model_id_for_request(&mgr, &model_id);
                if model_id != resolved && !model_id.is_empty() {
                    tracing::warn!(
                        "Completions: requested model '{}' not loaded; serving default '{}'",
                        model_id,
                        resolved
                    );
                }
                (b, resolved)
            }
            None => {
                let available: Vec<_> = mgr.list().iter().map(|m| m.id.clone()).collect();
                return (
                    StatusCode::NOT_FOUND,
                    Json(serde_json::json!({
                        "error": format!("No model loaded. Requested: '{}'. Available models: {:?}",
                            model_id, available)
                    })),
                )
                    .into_response();
            }
        }
    };
    // model_manager lock is now released — inference below runs lock-free.
    let backend = maybe_recover_backend(&state, &resolved_model_id, backend).await;

    // Apply per-model profile defaults to omitted completion fields.
    let mut comp_req = comp_req;
    {
        let profile = {
            let mgr = state.model_manager.lock().await;
            mgr.get_profile(&resolved_model_id)
        };
        let eff = profile.resolve(&state.inference_defaults);
        if comp_req.temperature.is_none() {
            comp_req.temperature = Some(eff.temperature);
        }
        if comp_req.top_p.is_none() {
            comp_req.top_p = Some(eff.top_p);
        }
        if comp_req.max_tokens.is_none() {
            comp_req.max_tokens = Some(eff.max_tokens);
        }
    }

    let public_model = public_model_name(
        &model_id,
        &resolved_model_id,
        backend.model_info().map(|i| i.name.clone()),
    );

    if comp_req.stream {
        let (tx, rx) = tokio::sync::mpsc::channel::<StreamChunk>(100);
        let model_name = public_model.clone();
        let stream_id = format!("cmpl-{}", uuid::Uuid::new_v4());
        let created = chrono::Utc::now().timestamp();

        let metrics = state.metrics.clone();
        let api_key_mgr_clone = state.api_key_manager.clone();
        let auth_key_id_clone = auth_key_id.clone();
        // Spawn the inference on the resolved backend Arc — no manager lock is
        // held while streaming, so other requests are never blocked.
        tokio::spawn(async move {
            if let Err(e) = backend.complete_stream(comp_req, tx).await {
                tracing::error!("Stream error: {}", e);
            }
        });

        let stream = async_stream::stream! {
            // Keep semaphore permit & active_requests count alive until stream completes
            let _permit = _permit;
            let mut rx = rx;
            while let Some(chunk) = rx.recv().await {
                if chunk.done {
                    if let Some(stats) = &chunk.stats {
                        metrics.record_tokens(&model_name, stats.tokens_prompt, stats.tokens_generated);

                        // Record token usage for API key
                        if let Some(ref key_id) = auth_key_id_clone {
                            if let Some(ref mgr_arc) = api_key_mgr_clone {
                                let mut mgr = mgr_arc.lock().await;
                                if let Some(key) = mgr.get_key(key_id).cloned() {
                                    mgr.record_usage(&key, stats.tokens_prompt as u64, stats.tokens_generated as u64);
                                }
                            }
                        }
                    }
                    let finish_reason = chunk
                        .finish_reason
                        .clone()
                        .unwrap_or_else(|| "stop".to_string());
                    let mut choice = serde_json::json!({
                        "index": 0,
                        "text": "",
                        "finish_reason": finish_reason,
                    });
                    if let Some(ref sr) = chunk.stop_reason {
                        choice["stop_reason"] = serde_json::Value::String(sr.clone());
                    }
                    let mut json = serde_json::json!({
                        "id": stream_id,
                        "object": "text_completion",
                        "created": created,
                        "model": model_name,
                        "choices": [choice],
                    });
                    if let Some(stats) = &chunk.stats {
                        json["usage"] = serde_json::json!({
                            "prompt_tokens": stats.tokens_prompt,
                            "completion_tokens": stats.tokens_generated,
                            "total_tokens": stats.tokens_prompt + stats.tokens_generated,
                        });
                    }
                    yield Ok::<Event, std::convert::Infallible>(
                        Event::default().data(json.to_string())
                    );
                    yield Ok(Event::default().data("[DONE]"));
                    break;
                }
                let json = serde_json::json!({
                    "id": stream_id,
                    "object": "text_completion",
                    "created": created,
                    "model": model_name,
                    "choices": [{
                        "index": 0,
                        "text": chunk.text,
                        "finish_reason": null,
                    }],
                });
                yield Ok::<Event, std::convert::Infallible>(
                    Event::default().data(json.to_string())
                );
            }
        };

        Sse::new(stream)
            .keep_alive(KeepAlive::default())
            .into_response()
    } else {
        match backend.complete(comp_req).await {
            Ok(resp) => {
                state.metrics.record_tokens(
                    &resp.model,
                    resp.stats.tokens_prompt,
                    resp.stats.tokens_generated,
                );

                // Record token usage for API key
                if let Some(ref key_id) = auth_key_id {
                    if let Some(ref mgr_arc) = state.api_key_manager {
                        let mut mgr = mgr_arc.lock().await;
                        if let Some(key) = mgr.get_key(key_id).cloned() {
                            mgr.record_usage(
                                &key,
                                resp.stats.tokens_prompt as u64,
                                resp.stats.tokens_generated as u64,
                            );
                        }
                    }
                }

                let mut choice = serde_json::json!({
                    "index": 0,
                    "text": resp.text,
                    "finish_reason": "stop",
                });
                if let Some(ref sr) = resp.stop_reason {
                    choice["stop_reason"] = serde_json::Value::String(sr.clone());
                }
                let json = serde_json::json!({
                    "id": format!("cmpl-{}", uuid::Uuid::new_v4()),
                    "object": "text_completion",
                    "created": chrono::Utc::now().timestamp(),
                    "model": public_model,
                    "choices": [choice],
                    "usage": {
                        "prompt_tokens": resp.stats.tokens_prompt,
                        "completion_tokens": resp.stats.tokens_generated,
                        "total_tokens": resp.stats.tokens_prompt + resp.stats.tokens_generated,
                    },
                });
                with_queue_headers(&state, queue_pos, Json(json).into_response())
            }
            Err(e) => {
                tracing::error!("Completion error: {}", e);
                state
                    .metrics
                    .errors_total
                    .with_label_values(&["/v1/completions", "inference"])
                    .inc();
                StatusCode::INTERNAL_SERVER_ERROR.into_response()
            }
        }
    }
}

/// Upload an image file for use in multimodal chat completions.
/// Returns a data URI that can be used as image_url in chat messages.
async fn upload_file(
    State(state): State<AppState>,
    headers: HeaderMap,
    ConnectInfo(addr): ConnectInfo<std::net::SocketAddr>,
    mut multipart: axum::extract::Multipart,
) -> Response {
    if !check_auth_any(
        &headers,
        &state,
        client_ip_from_req(&headers, &state, &addr),
    )
    .await
    {
        return StatusCode::UNAUTHORIZED.into_response();
    }

    let mut file_data: Option<Vec<u8>> = None;
    let mut filename: Option<String> = None;
    let mut content_type: Option<String> = None;

    while let Ok(Some(field)) = multipart.next_field().await {
        let name = field.name().unwrap_or("").to_string();
        if name == "file" {
            filename = field.file_name().map(|s| s.to_string());
            content_type = field.content_type().map(|s| s.to_string());
            match field.bytes().await {
                Ok(bytes) => {
                    file_data = Some(bytes.to_vec());
                }
                Err(e) => {
                    return (
                        StatusCode::BAD_REQUEST,
                        Json(serde_json::json!({"error": format!("Failed to read file: {}", e)})),
                    )
                        .into_response();
                }
            }
        }
    }

    let data = match file_data {
        Some(d) => d,
        None => {
            return (
                StatusCode::BAD_REQUEST,
                Json(serde_json::json!({"error": "No file uploaded. Use multipart form with 'file' field."})),
            )
                .into_response();
        }
    };

    let mime = content_type.unwrap_or_else(|| {
        let name = filename.as_deref().unwrap_or("");
        if name.ends_with(".png") {
            "image/png".to_string()
        } else if name.ends_with(".jpg") || name.ends_with(".jpeg") {
            "image/jpeg".to_string()
        } else if name.ends_with(".gif") {
            "image/gif".to_string()
        } else if name.ends_with(".webp") {
            "image/webp".to_string()
        } else if name.ends_with(".bmp") {
            "image/bmp".to_string()
        } else {
            "application/octet-stream".to_string()
        }
    });

    if !mime.starts_with("image/") {
        return (
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            Json(serde_json::json!({"error": format!("Only image files are supported, got: {}", mime)})),
        )
            .into_response();
    }

    let b64 = base64::Engine::encode(&base64::engine::general_purpose::STANDARD, &data);
    let data_uri = format!("data:{};base64,{}", mime, b64);

    let file_id = uuid::Uuid::new_v4().to_string();
    let response = serde_json::json!({
        "id": file_id,
        "object": "file",
        "bytes": data.len(),
        "created_at": chrono::Utc::now().timestamp(),
        "filename": filename.unwrap_or_else(|| "upload".to_string()),
        "purpose": "vision",
        "url": data_uri,
    });

    Json(response).into_response()
}

// ── Audio transcription endpoint (OpenAI-compatible) ──────────────────

/// Transcribe audio using a Whisper model.
///
/// This endpoint accepts multipart form data with:
/// - `file`: the audio file (wav, mp3, flac, etc.)
/// - `model`: the Whisper model name/path (GGUF)
/// - `language`: optional language hint (e.g. "en", "pt")
/// - `response_format`: optional output format (text, json, srt, vtt)
/// - `translate`: optional, translate to English
#[tracing::instrument(skip_all, fields(endpoint = "/v1/audio/transcriptions"))]
async fn transcribe_audio(
    State(state): State<AppState>,
    headers: HeaderMap,
    ConnectInfo(addr): ConnectInfo<std::net::SocketAddr>,
    mut multipart: axum::extract::Multipart,
) -> Response {
    if !check_auth_any(
        &headers,
        &state,
        client_ip_from_req(&headers, &state, &addr),
    )
    .await
    {
        return StatusCode::UNAUTHORIZED.into_response();
    }

    let mut file_data: Option<Vec<u8>> = None;
    let mut filename: Option<String> = None;
    let mut model_name: Option<String> = None;
    let mut language: Option<String> = None;
    let mut response_format: Option<String> = None;
    let mut translate: Option<bool> = None;

    while let Ok(Some(field)) = multipart.next_field().await {
        let name = field.name().unwrap_or("").to_string();
        match name.as_str() {
            "file" | "audio" => {
                filename = field.file_name().map(|s| s.to_string());
                match field.bytes().await {
                    Ok(bytes) => file_data = Some(bytes.to_vec()),
                    Err(e) => {
                        return (
                            StatusCode::BAD_REQUEST,
                            Json(
                                serde_json::json!({"error": format!("Failed to read file: {}", e)}),
                            ),
                        )
                            .into_response();
                    }
                }
            }
            "model" => {
                if let Ok(bytes) = field.bytes().await {
                    model_name = Some(String::from_utf8_lossy(&bytes).to_string());
                }
            }
            "language" => {
                if let Ok(bytes) = field.bytes().await {
                    language = Some(String::from_utf8_lossy(&bytes).to_string());
                }
            }
            "response_format" => {
                if let Ok(bytes) = field.bytes().await {
                    response_format = Some(String::from_utf8_lossy(&bytes).to_string());
                }
            }
            "translate" => {
                if let Ok(bytes) = field.bytes().await {
                    let val = String::from_utf8_lossy(&bytes).to_string();
                    translate = Some(val == "true" || val == "1");
                }
            }
            _ => {
                // Skip unknown fields
                let _ = field.bytes().await;
            }
        }
    }

    let audio_data = match file_data {
        Some(d) => d,
        None => {
            return (
                StatusCode::BAD_REQUEST,
                Json(serde_json::json!({"error": "No audio file uploaded. Use multipart form with 'file' field."})),
            )
                .into_response();
        }
    };

    let model = match model_name {
        Some(m) => m,
        None => {
            return (
                StatusCode::BAD_REQUEST,
                Json(serde_json::json!({"error": "Missing 'model' field. Specify a Whisper model name or path."})),
            )
                .into_response();
        }
    };

    // Resolve model path
    let model_path = match resolve_model_path(&model, &state).await {
        Ok(p) => p,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(serde_json::json!({"error": e})),
            )
                .into_response();
        }
    };

    // Create WhisperBackend (auto-downloads whisper-cli if needed)
    let backend = match athenas_inference::WhisperBackend::new().await {
        Ok(b) => b,
        Err(e) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(
                    serde_json::json!({"error": format!("Failed to init whisper backend: {}", e)}),
                ),
            )
                .into_response();
        }
    };

    let request = athenas_inference::TranscriptionRequest {
        audio_data,
        filename: sanitize_upload_filename(filename.as_deref(), "audio.wav"),
        model: model_path,
        language: language.filter(|l| l != "auto"),
        response_format: response_format.or(Some("json".to_string())),
        translate,
        max_len: None,
    };

    match backend.transcribe(&request).await {
        Ok(resp) => {
            let format = request.response_format.as_deref().unwrap_or("json");
            match format {
                "text" => (StatusCode::OK, resp.text).into_response(),
                "srt" => {
                    let mut srt = String::new();
                    for seg in &resp.segments {
                        srt.push_str(&format!(
                            "{}\n{} --> {}\n{}\n\n",
                            seg.id + 1,
                            format_srt_time(seg.start),
                            format_srt_time(seg.end),
                            seg.text
                        ));
                    }
                    (StatusCode::OK, [("content-type", "text/plain")], srt).into_response()
                }
                "vtt" => {
                    let mut vtt = String::from("WEBVTT\n\n");
                    for seg in &resp.segments {
                        vtt.push_str(&format!(
                            "{} --> {}\n{}\n\n",
                            format_vtt_time(seg.start),
                            format_vtt_time(seg.end),
                            seg.text
                        ));
                    }
                    (StatusCode::OK, [("content-type", "text/vtt")], vtt).into_response()
                }
                _ => Json(resp).into_response(),
            }
        }
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({"error": format!("Transcription failed: {}", e)})),
        )
            .into_response(),
    }
}

fn looks_like_filesystem_model_path(s: &str) -> bool {
    let s = s.trim();
    if s.is_empty() {
        return false;
    }
    if s.starts_with('/') || s.starts_with("\\\\") {
        return true;
    }
    if s.len() > 1 && s.as_bytes()[1] == b':' {
        return true;
    }
    if s.contains('/') || s.contains('\\') {
        return true;
    }
    let lower = s.to_ascii_lowercase();
    lower.ends_with(".gguf") || lower.ends_with(".safetensors") || lower.ends_with(".onnx")
}

fn model_stem_from_path(path: &str) -> Option<String> {
    std::path::Path::new(path)
        .file_stem()
        .and_then(|s| s.to_str())
        .map(str::to_string)
}

/// Identifier safe to expose in API responses (never a host filesystem path).
fn public_model_name(
    request_model: &str,
    loaded_id: &str,
    backend_info_name: Option<String>,
) -> String {
    for candidate in [request_model, loaded_id] {
        if !candidate.is_empty() && !looks_like_filesystem_model_path(candidate) {
            return candidate.to_string();
        }
    }
    if let Some(ref name) = backend_info_name {
        if !name.is_empty() && !looks_like_filesystem_model_path(name) {
            return name.clone();
        }
    }
    model_stem_from_path(request_model)
        .or_else(|| model_stem_from_path(loaded_id))
        .or_else(|| backend_info_name.as_deref().and_then(model_stem_from_path))
        .unwrap_or_else(|| "unknown".to_string())
}

fn set_json_model_field(resp: &mut serde_json::Value, public_name: &str) {
    if let Some(obj) = resp.as_object_mut() {
        obj.insert(
            "model".to_string(),
            serde_json::Value::String(public_name.to_string()),
        );
    }
}

fn loaded_model_id_for_request(
    mgr: &crate::model_manager::ModelManager,
    requested: &str,
) -> String {
    if !requested.is_empty() && mgr.list().iter().any(|m| m.id == requested) {
        return requested.to_string();
    }
    mgr.default_id()
        .map(|s| s.to_string())
        .unwrap_or_else(|| requested.to_string())
}

/// Resolve a model name/ID to a file path on disk.
async fn resolve_model_path(model: &str, _state: &AppState) -> Result<String, String> {
    // If it's a direct path that exists, use it
    if std::path::Path::new(model).exists() {
        return Ok(model.to_string());
    }

    // Search in model registry
    let config = athenas_core::config::AppConfig::load()
        .map_err(|e| format!("Failed to load config: {}", e))?;
    let registry = athenas_core::model_registry::ModelRegistry::new(config.paths.models_dir);

    registry
        .find_model(model)
        .map(|m| m.file_path.to_string_lossy().to_string())
        .map_err(|e| format!("Model '{}' not found: {}", model, e))
}

fn format_srt_time(secs: f64) -> String {
    let hours = (secs / 3600.0) as u64;
    let mins = ((secs % 3600.0) / 60.0) as u64;
    let seconds = (secs % 60.0) as u64;
    let millis = ((secs % 1.0) * 1000.0) as u64;
    format!("{:02}:{:02}:{:02},{:03}", hours, mins, seconds, millis)
}

fn format_vtt_time(secs: f64) -> String {
    let hours = (secs / 3600.0) as u64;
    let mins = ((secs % 3600.0) / 60.0) as u64;
    let seconds = (secs % 60.0) as u64;
    let millis = ((secs % 1.0) * 1000.0) as u64;
    format!("{:02}:{:02}:{:02}.{:03}", hours, mins, seconds, millis)
}

// ── Multi-model management endpoints ──────────────────────────────────

/// Re-read inference defaults from disk so reload-via-API picks up F5
/// changes without restarting `athenas serve`.
async fn inference_config_for_load(
    fallback: &athenas_core::InferenceConfig,
) -> athenas_core::InferenceConfig {
    match tokio::task::spawn_blocking(athenas_core::AppConfig::load).await {
        Ok(Ok(cfg)) => cfg.inference,
        _ => fallback.clone(),
    }
}

#[derive(Debug, Deserialize)]
struct LoadModelRequest {
    model_path: String,
    backend: Option<String>,
    gpu_layers: Option<i32>,
    context_size: Option<u32>,
    batch_size: Option<u32>,
    threads: Option<u32>,
    flash_attention: Option<bool>,
    reasoning_enabled: Option<bool>,
    reasoning_budget: Option<i32>,
    mmproj_path: Option<String>,
    /// LoRA adapter file paths to load
    #[serde(default)]
    lora_paths: Vec<String>,
    /// Number of parallel slots for batched inference
    parallel_slots: Option<u32>,
    set_default: Option<bool>,
    /// Bypass the RAM pre-flight check and model-count limit.
    #[serde(default)]
    force: bool,
}

#[tracing::instrument(skip_all, fields(endpoint = "/v1/models/load"))]
async fn load_model_endpoint(
    State(state): State<AppState>,
    headers: HeaderMap,
    ConnectInfo(addr): ConnectInfo<std::net::SocketAddr>,
    Json(req): Json<LoadModelRequest>,
) -> Response {
    if let Some(err_resp) = check_auth_for_key_mgmt(
        &headers,
        &state,
        client_ip_from_req(&headers, &state, &addr),
    )
    .await
    .into_error_response()
    {
        return err_resp;
    }

    // Pre-flight: enforce the model count limit
    if state.max_loaded_models > 0 && !req.force {
        let count = state.model_manager.lock().await.count();
        if count >= state.max_loaded_models as usize {
            return (
                StatusCode::INSUFFICIENT_STORAGE,
                Json(serde_json::json!({
                    "error": format!(
                        "Model limit reached: {} model(s) loaded (max_loaded_models={}). \
                         Unload a model first, or retry with \"force\": true.",
                        count, state.max_loaded_models
                    ),
                })),
            )
                .into_response();
        }
    }

    let inference = inference_config_for_load(&state.inference_defaults).await;

    let (mut app_config, saved_profile) = {
        let model_path_clone = req.model_path.clone();
        tokio::task::spawn_blocking(move || {
            let cfg = athenas_core::AppConfig::load().unwrap_or_default();
            let prof = athenas_core::ModelProfileStore::default_store().load(&model_path_clone);
            (cfg, prof)
        })
        .await
        .unwrap_or_else(|_| {
            (
                athenas_core::AppConfig::default(),
                athenas_core::ModelProfile::default(),
            )
        })
    };
    app_config.inference = inference.clone();

    let mut load_config =
        ModelLoadConfig::from_profile(req.model_path.clone(), &app_config, &saved_profile);
    // Apply explicit per-request overrides from POST /v1/models/load ONLY when provided,
    // so saved per-model profile settings (context_size, parallel_slots, batch_size,
    // gpu_layers, etc.) are never clobbered by global defaults.
    if let Some(gl) = req.gpu_layers {
        load_config.gpu_layers = gl;
    }
    if let Some(ctx) = req.context_size {
        load_config.context_size = ctx;
    }
    if let Some(bs) = req.batch_size {
        load_config.batch_size = bs;
    }
    if inference.auto_resource_limits && load_config.batch_size > load_config.context_size {
        load_config.batch_size = load_config.context_size;
    }
    load_config.ubatch_size = load_config.ubatch_size.min(load_config.batch_size).max(1);
    if let Some(t) = req.threads {
        load_config.threads = t;
    }
    if let Some(fa) = req.flash_attention {
        load_config.flash_attention = fa;
    }
    if let Some(re) = req.reasoning_enabled {
        load_config.reasoning_enabled = re;
    }
    if let Some(rb) = req.reasoning_budget {
        load_config.reasoning_budget = rb;
    }
    if req.mmproj_path.is_some() {
        load_config.mmproj_path = req.mmproj_path;
    }
    if !req.lora_paths.is_empty() {
        load_config.lora_paths = req.lora_paths.clone();
    }
    if let Some(ps) = req.parallel_slots {
        load_config.parallel_slots = ps;
    }
    load_config.auto_install_deps = state.auto_install_deps;

    let backend_type = match req.backend.as_deref() {
        Some("llama.cpp") | Some("llamacpp") | Some("llama") => athenas_core::BackendType::LlamaCpp,
        Some("vllm") => athenas_core::BackendType::Vllm,
        Some("onnx") => athenas_core::BackendType::Onnx,
        Some("magnitude") => athenas_core::BackendType::Magnitude,
        _ => athenas_core::BackendType::Auto,
    };

    // Hardware detection doubles as a fresh memory/VRAM read for the
    // pre-flight check below (vram_used reflects already-loaded models).
    let hardware = match tokio::task::spawn_blocking(athenas_core::HardwareDetector::detect).await {
        Ok(Ok(h)) => h,
        Ok(Err(e)) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({"error": format!("Hardware detection failed: {}", e)})),
            )
                .into_response();
        }
        Err(e) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({"error": format!("Hardware detection failed: {}", e)})),
            )
                .into_response();
        }
    };

    // Pre-flight: estimate where the model footprint lands (RAM vs VRAM
    // depends on gpu_layers) and compare against what's actually free.
    // Each loaded model spawns its own llama-server process — without
    // this, OOM is one request away.
    if state.load_ram_check && !req.force {
        let model_path = req.model_path.clone();
        let (size_mb, is_onnx) = tokio::task::spawn_blocking(move || {
            let p = std::path::PathBuf::from(&model_path);
            // ONNX models are directories — count them recursively.
            let size = if p.is_dir() {
                athenas_core::dir_size(&p) / (1024 * 1024)
            } else {
                std::fs::metadata(&p)
                    .map(|m| m.len() / (1024 * 1024))
                    .unwrap_or(0)
            };
            (size, athenas_core::is_onnx_model_path(&p))
        })
        .await
        .unwrap_or((0, false));

        if size_mb > 0 {
            let ctx = load_config.context_size;
            // ONNX ignores gpu_layers without a GPU execution provider —
            // count it fully against RAM.
            let gpu_layers = if is_onnx && !athenas_inference::GPU_OFFLOAD_CAPABLE {
                0
            } else {
                load_config.gpu_layers
            };
            let est = athenas_core::estimate_model_memory(size_mb, ctx, gpu_layers, &hardware);
            if let Some((resource, needed, avail)) = est.shortfall(&hardware) {
                return (
                    StatusCode::INSUFFICIENT_STORAGE,
                    Json(serde_json::json!({
                        "error": format!(
                            "Not enough {}: model needs ~{}MB but only {}MB available. \
                             Reduce context_size/gpu_layers, or retry with \"force\": true.",
                            resource, needed, avail
                        ),
                        "resource": resource,
                        "estimated_mb": needed,
                        "available_mb": avail,
                    })),
                )
                    .into_response();
            }
        }
    }

    let mut backend =
        match BackendFactory::create_for_model(backend_type, &hardware, &req.model_path) {
            Ok(b) => b,
            Err(e) => {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(serde_json::json!({"error": format!("Failed to create backend: {}", e)})),
                )
                    .into_response();
            }
        };

    let stored_load_config = load_config.clone();
    if let Err(e) = backend.load_model(load_config).await {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({"error": format!("Failed to load model: {}", e)})),
        )
            .into_response();
    }

    let model_info = backend.model_info();
    let model_name = model_info
        .as_ref()
        .map(|i| i.name.clone())
        .unwrap_or_else(|| "unknown".to_string());
    let backend_name = backend.name().to_string();

    let mut mgr = state.model_manager.lock().await;
    let model_id = mgr.add_with_config(backend, Some(stored_load_config), saved_profile);

    if req.set_default.unwrap_or(true) {
        let _ = mgr.set_default(&model_id);
    }

    let count = mgr.count();

    Json(serde_json::json!({
        "status": "loaded",
        "model_id": model_id,
        "model_name": model_name,
        "backend": backend_name,
        "models_loaded": count,
        "is_default": mgr.default_id() == Some(&model_id),
    }))
    .into_response()
}

#[derive(Debug, Deserialize)]
struct UnloadModelRequest {
    model_id: String,
}

async fn unload_model_endpoint(
    State(state): State<AppState>,
    headers: HeaderMap,
    ConnectInfo(addr): ConnectInfo<std::net::SocketAddr>,
    Json(req): Json<UnloadModelRequest>,
) -> Response {
    if let Some(err_resp) = check_auth_for_key_mgmt(
        &headers,
        &state,
        client_ip_from_req(&headers, &state, &addr),
    )
    .await
    .into_error_response()
    {
        return err_resp;
    }

    let mut mgr = state.model_manager.lock().await;

    match mgr.remove(&req.model_id).await {
        Ok(()) => {
            let count = mgr.count();
            let default = mgr.default_id().map(|s| s.to_string());
            Json(serde_json::json!({
                "status": "unloaded",
                "model_id": req.model_id,
                "models_loaded": count,
                "default_model": default,
            }))
            .into_response()
        }
        Err(e) => (StatusCode::NOT_FOUND, Json(serde_json::json!({"error": e}))).into_response(),
    }
}

#[derive(Debug, Deserialize)]
struct SetDefaultModelRequest {
    model_id: String,
}

#[tracing::instrument(skip_all, fields(endpoint = "/v1/models/default"))]
async fn set_default_model_endpoint(
    State(state): State<AppState>,
    headers: HeaderMap,
    ConnectInfo(addr): ConnectInfo<std::net::SocketAddr>,
    Json(req): Json<SetDefaultModelRequest>,
) -> Response {
    if let Some(err_resp) = check_auth_for_key_mgmt(
        &headers,
        &state,
        client_ip_from_req(&headers, &state, &addr),
    )
    .await
    .into_error_response()
    {
        return err_resp;
    }

    let mut mgr = state.model_manager.lock().await;

    match mgr.set_default(&req.model_id) {
        Ok(()) => {
            let count = mgr.count();
            Json(serde_json::json!({
                "status": "ok",
                "default_model": req.model_id,
                "models_loaded": count,
            }))
            .into_response()
        }
        Err(e) => (StatusCode::NOT_FOUND, Json(serde_json::json!({"error": e}))).into_response(),
    }
}

// ── Session management endpoints ─────────────────────────────────────

#[derive(Debug, Deserialize)]
struct CreateSessionRequest {
    session_id: Option<String>,
    system_prompt: Option<String>,
    model: Option<String>,
}

async fn create_session(
    State(state): State<AppState>,
    headers: HeaderMap,
    ConnectInfo(addr): ConnectInfo<std::net::SocketAddr>,
    Json(req): Json<CreateSessionRequest>,
) -> Response {
    if !check_auth_any(
        &headers,
        &state,
        client_ip_from_req(&headers, &state, &addr),
    )
    .await
    {
        return StatusCode::UNAUTHORIZED.into_response();
    }

    let mut sm = state.session_manager.lock().await;
    let id = sm.create(req.session_id);

    if let Some(sys) = req.system_prompt {
        if let Some(session) = sm.get_mut(&id) {
            session.system_prompt = Some(sys);
        }
    }
    if let Some(model) = req.model {
        if let Some(session) = sm.get_mut(&id) {
            session.model_id = Some(model);
        }
    }

    let info = sm.get(&id).map(|s| SessionInfo {
        id: s.id.clone(),
        model_id: s.model_id.clone(),
        message_count: s.messages.len(),
        slot_id: s.slot_id,
        slot_cache_warm: s.slot_cache_warm,
        created_at_secs: s.created_at.elapsed().as_secs(),
        last_active_secs: s.last_active.elapsed().as_secs(),
        system_prompt: s.system_prompt.clone(),
    });

    Json(serde_json::json!({
        "status": "created",
        "session": info,
    }))
    .into_response()
}

async fn list_sessions(
    State(state): State<AppState>,
    headers: HeaderMap,
    ConnectInfo(addr): ConnectInfo<std::net::SocketAddr>,
) -> Response {
    if !check_auth_any(
        &headers,
        &state,
        client_ip_from_req(&headers, &state, &addr),
    )
    .await
    {
        return StatusCode::UNAUTHORIZED.into_response();
    }

    let sm = state.session_manager.lock().await;
    let sessions: Vec<SessionInfo> = sm.list();

    Json(serde_json::json!({
        "sessions": sessions,
        "total": sessions.len(),
    }))
    .into_response()
}

async fn get_session(
    State(state): State<AppState>,
    headers: HeaderMap,
    ConnectInfo(addr): ConnectInfo<std::net::SocketAddr>,
    axum::extract::Path(id): axum::extract::Path<String>,
) -> Response {
    if !check_auth_any(
        &headers,
        &state,
        client_ip_from_req(&headers, &state, &addr),
    )
    .await
    {
        return StatusCode::UNAUTHORIZED.into_response();
    }

    let sm = state.session_manager.lock().await;
    match sm.get(&id) {
        Some(session) => {
            let info = SessionInfo {
                id: session.id.clone(),
                model_id: session.model_id.clone(),
                message_count: session.messages.len(),
                slot_id: session.slot_id,
                slot_cache_warm: session.slot_cache_warm,
                created_at_secs: session.created_at.elapsed().as_secs(),
                last_active_secs: session.last_active.elapsed().as_secs(),
                system_prompt: session.system_prompt.clone(),
            };
            Json(serde_json::json!({"session": info})).into_response()
        }
        None => (
            StatusCode::NOT_FOUND,
            Json(serde_json::json!({"error": format!("Session '{}' not found", id)})),
        )
            .into_response(),
    }
}

async fn delete_session(
    State(state): State<AppState>,
    headers: HeaderMap,
    ConnectInfo(addr): ConnectInfo<std::net::SocketAddr>,
    axum::extract::Path(id): axum::extract::Path<String>,
) -> Response {
    if !check_auth_any(
        &headers,
        &state,
        client_ip_from_req(&headers, &state, &addr),
    )
    .await
    {
        return StatusCode::UNAUTHORIZED.into_response();
    }

    let mut sm = state.session_manager.lock().await;
    if sm.remove(&id) {
        Json(serde_json::json!({"status": "deleted", "session_id": id})).into_response()
    } else {
        (
            StatusCode::NOT_FOUND,
            Json(serde_json::json!({"error": format!("Session '{}' not found", id)})),
        )
            .into_response()
    }
}

async fn get_session_messages(
    State(state): State<AppState>,
    headers: HeaderMap,
    ConnectInfo(addr): ConnectInfo<std::net::SocketAddr>,
    axum::extract::Path(id): axum::extract::Path<String>,
) -> Response {
    if !check_auth_any(
        &headers,
        &state,
        client_ip_from_req(&headers, &state, &addr),
    )
    .await
    {
        return StatusCode::UNAUTHORIZED.into_response();
    }

    let sm = state.session_manager.lock().await;
    match sm.get(&id) {
        Some(session) => {
            let messages: Vec<serde_json::Value> = session
                .messages
                .iter()
                .map(|m| {
                    let role = match m.role {
                        Role::System => "system",
                        Role::User => "user",
                        Role::Assistant => "assistant",
                        Role::Tool => "tool",
                    };
                    serde_json::json!({
                        "role": role,
                        "content": m.content.as_text(),
                    })
                })
                .collect();

            Json(serde_json::json!({
                "session_id": id,
                "messages": messages,
                "count": messages.len(),
            }))
            .into_response()
        }
        None => (
            StatusCode::NOT_FOUND,
            Json(serde_json::json!({"error": format!("Session '{}' not found", id)})),
        )
            .into_response(),
    }
}

#[derive(Debug, Deserialize)]
struct SetSystemPromptRequest {
    system_prompt: String,
}

async fn set_session_system_prompt(
    State(state): State<AppState>,
    headers: HeaderMap,
    ConnectInfo(addr): ConnectInfo<std::net::SocketAddr>,
    axum::extract::Path(id): axum::extract::Path<String>,
    Json(req): Json<SetSystemPromptRequest>,
) -> Response {
    if !check_auth_any(
        &headers,
        &state,
        client_ip_from_req(&headers, &state, &addr),
    )
    .await
    {
        return StatusCode::UNAUTHORIZED.into_response();
    }

    let mut sm = state.session_manager.lock().await;
    match sm.get_mut(&id) {
        Some(session) => {
            session.system_prompt = Some(req.system_prompt);
            Json(serde_json::json!({"status": "updated", "session_id": id})).into_response()
        }
        None => (
            StatusCode::NOT_FOUND,
            Json(serde_json::json!({"error": format!("Session '{}' not found", id)})),
        )
            .into_response(),
    }
}

async fn purge_expired_sessions(
    State(state): State<AppState>,
    headers: HeaderMap,
    ConnectInfo(addr): ConnectInfo<std::net::SocketAddr>,
) -> Response {
    if !check_auth_any(
        &headers,
        &state,
        client_ip_from_req(&headers, &state, &addr),
    )
    .await
    {
        return StatusCode::UNAUTHORIZED.into_response();
    }

    let mut sm = state.session_manager.lock().await;
    let purged = sm.purge_expired();

    Json(serde_json::json!({
        "status": "purged",
        "sessions_removed": purged,
        "sessions_remaining": sm.count(),
    }))
    .into_response()
}

// ── Slot management endpoints ────────────────────────────────────────

async fn list_slots(
    State(state): State<AppState>,
    headers: HeaderMap,
    ConnectInfo(addr): ConnectInfo<std::net::SocketAddr>,
) -> Response {
    if !check_auth_any(
        &headers,
        &state,
        client_ip_from_req(&headers, &state, &addr),
    )
    .await
    {
        return StatusCode::UNAUTHORIZED.into_response();
    }

    let Some(ref slot_mgr) = state.slot_manager else {
        return (
            StatusCode::NOT_IMPLEMENTED,
            Json(serde_json::json!({"error": "Slot manager not configured. Only available with llama-server backend."})),
        )
            .into_response();
    };

    match slot_mgr.list_slots().await {
        Ok(slots) => Json(serde_json::json!({"slots": slots})).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({"error": e.to_string()})),
        )
            .into_response(),
    }
}

#[derive(Debug, Deserialize)]
struct SaveSlotRequest {
    checkpoint_name: String,
}

async fn save_slot(
    State(state): State<AppState>,
    headers: HeaderMap,
    ConnectInfo(addr): ConnectInfo<std::net::SocketAddr>,
    axum::extract::Path(slot_id): axum::extract::Path<i32>,
    Json(req): Json<SaveSlotRequest>,
) -> Response {
    if !check_auth_any(
        &headers,
        &state,
        client_ip_from_req(&headers, &state, &addr),
    )
    .await
    {
        return StatusCode::UNAUTHORIZED.into_response();
    }

    let Some(ref slot_mgr) = state.slot_manager else {
        return api_error(
            StatusCode::NOT_IMPLEMENTED,
            "invalid_request_error",
            "Slot manager not configured",
        );
    };

    if !is_valid_checkpoint_name(&req.checkpoint_name) {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "Invalid checkpoint_name: path separators and '..' are not allowed",
        );
    }

    match slot_mgr.save_slot(slot_id, &req.checkpoint_name).await {
        Ok(()) => Json(serde_json::json!({
            "status": "saved",
            "slot_id": slot_id,
            "checkpoint": req.checkpoint_name,
        }))
        .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({"error": e.to_string()})),
        )
            .into_response(),
    }
}

async fn restore_slot(
    State(state): State<AppState>,
    headers: HeaderMap,
    ConnectInfo(addr): ConnectInfo<std::net::SocketAddr>,
    axum::extract::Path(slot_id): axum::extract::Path<i32>,
    Json(req): Json<SaveSlotRequest>,
) -> Response {
    if !check_auth_any(
        &headers,
        &state,
        client_ip_from_req(&headers, &state, &addr),
    )
    .await
    {
        return StatusCode::UNAUTHORIZED.into_response();
    }

    let Some(ref slot_mgr) = state.slot_manager else {
        return api_error(
            StatusCode::NOT_IMPLEMENTED,
            "invalid_request_error",
            "Slot manager not configured",
        );
    };

    if !is_valid_checkpoint_name(&req.checkpoint_name) {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "Invalid checkpoint_name: path separators and '..' are not allowed",
        );
    }

    match slot_mgr.restore_slot(slot_id, &req.checkpoint_name).await {
        Ok(()) => Json(serde_json::json!({
            "status": "restored",
            "slot_id": slot_id,
            "checkpoint": req.checkpoint_name,
        }))
        .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({"error": e.to_string()})),
        )
            .into_response(),
    }
}

async fn erase_slot(
    State(state): State<AppState>,
    headers: HeaderMap,
    ConnectInfo(addr): ConnectInfo<std::net::SocketAddr>,
    axum::extract::Path(slot_id): axum::extract::Path<i32>,
) -> Response {
    if !check_auth_any(
        &headers,
        &state,
        client_ip_from_req(&headers, &state, &addr),
    )
    .await
    {
        return StatusCode::UNAUTHORIZED.into_response();
    }

    let Some(ref slot_mgr) = state.slot_manager else {
        return (
            StatusCode::NOT_IMPLEMENTED,
            Json(serde_json::json!({"error": "Slot manager not configured"})),
        )
            .into_response();
    };

    match slot_mgr.erase_slot(slot_id).await {
        Ok(()) => Json(serde_json::json!({
            "status": "erased",
            "slot_id": slot_id,
        }))
        .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({"error": e.to_string()})),
        )
            .into_response(),
    }
}

// ─── Embeddings ───

#[derive(Debug, Deserialize)]
struct EmbeddingsApiRequest {
    model: Option<String>,
    input: serde_json::Value,
    #[serde(default = "default_encoding_format_api")]
    encoding_format: Option<String>,
}

fn default_encoding_format_api() -> Option<String> {
    Some("float".to_string())
}

// ─── Tokenize endpoint ───

#[derive(Debug, Deserialize)]
struct TokenizeApiRequest {
    /// Text to tokenize (accepts both `text` and llama.cpp-compatible `content`)
    #[serde(alias = "content")]
    text: String,
    /// Optional model ID (uses default loaded model if omitted)
    #[serde(default)]
    model: Option<String>,
    /// If true, treat `text` as comma-separated token IDs to detokenize
    #[serde(default)]
    detokenize: bool,
}

#[tracing::instrument(skip_all, fields(endpoint = "/v1/tokenize"))]
async fn tokenize(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<TokenizeApiRequest>,
) -> Response {
    let effective_model_for_auth =
        resolve_effective_model_for_auth(&state, req.model.as_deref()).await;
    // Auth check (same as embeddings)
    let auth_key_id: Option<String> =
        match check_auth_full(&headers, &state, effective_model_for_auth.as_deref()).await {
            AuthResult::NoAuthRequired => None,
            AuthResult::Allowed { key_id, .. } => Some(key_id),
            AuthResult::Unauthorized => {
                return api_error(
                    StatusCode::UNAUTHORIZED,
                    "authentication_error",
                    "Invalid or missing API key",
                );
            }
            AuthResult::RateLimited => {
                return api_error(
                    StatusCode::TOO_MANY_REQUESTS,
                    "rate_limit_error",
                    "Rate limit exceeded",
                );
            }
            AuthResult::QuotaExceeded => {
                return api_error(
                    StatusCode::TOO_MANY_REQUESTS,
                    "rate_limit_error",
                    "Daily token quota exceeded",
                );
            }
            AuthResult::Forbidden => {
                return api_error(
                    StatusCode::FORBIDDEN,
                    "permission_error",
                    "Model not allowed for this API key",
                );
            }
        };

    // Resolve backend
    let backend = {
        let mgr = state.model_manager.lock().await;
        req.model
            .as_deref()
            .and_then(|m| mgr.get(Some(m)))
            .or_else(|| mgr.get(None))
    };

    let Some(backend) = backend else {
        return api_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            "No model loaded",
        );
    };

    let result = backend
        .tokenize(TokenizeRequest {
            text: req.text,
            detokenize: req.detokenize,
        })
        .await;

    match result {
        Ok(resp) => {
            // Record usage for API key (tokenize uses prompt tokens)
            if let Some(ref key_id) = auth_key_id {
                if let Some(ref mgr_arc) = state.api_key_manager {
                    let mut mgr = mgr_arc.lock().await;
                    if let Some(key) = mgr.get_key(key_id).cloned() {
                        mgr.record_usage(&key, resp.count as u64, 0);
                    }
                }
            }
            Json(resp).into_response()
        }
        Err(e) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            e.to_string(),
        ),
    }
}

// ─── /v1/responses endpoint (OpenAI Responses API) ───

#[derive(Debug, Deserialize)]
struct ResponsesApiRequest {
    model: Option<String>,
    /// `input` can be a simple string or an array of messages (same format
    /// as chat completions `messages`).
    input: serde_json::Value,
    instructions: Option<String>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    max_output_tokens: Option<u32>,
    stream: Option<bool>,
    stop: Option<serde_json::Value>,
    seed: Option<u64>,
    tools: Option<serde_json::Value>,
    tool_choice: Option<serde_json::Value>,
    response_format: Option<serde_json::Value>,
    grammar: Option<String>,
}

/// Convert the `input` field (string or array of messages) into ChatMessage list.
fn parse_responses_input(
    input: &serde_json::Value,
    instructions: &Option<String>,
) -> Vec<ChatMessage> {
    let mut messages = Vec::new();

    // Prepend system instructions if provided
    if let Some(ref instr) = instructions {
        if !instr.is_empty() {
            messages.push(ChatMessage::system(instr.clone()));
        }
    }

    match input {
        serde_json::Value::String(s) => {
            messages.push(ChatMessage::user(s.clone()));
        }
        serde_json::Value::Array(arr) => {
            for item in arr {
                if let Some(role) = item.get("role").and_then(|r| r.as_str()) {
                    let content = match item.get("content") {
                        Some(serde_json::Value::String(s)) => MessageContent::Text(s.clone()),
                        Some(serde_json::Value::Array(_)) => {
                            // Parse as content parts (multimodal)
                            serde_json::from_value(item["content"].clone())
                                .map(MessageContent::Parts)
                                .unwrap_or(MessageContent::Text(String::new()))
                        }
                        _ => MessageContent::Text(String::new()),
                    };
                    let role_enum = match role {
                        "system" => Role::System,
                        "assistant" => Role::Assistant,
                        "tool" => Role::Tool,
                        _ => Role::User,
                    };
                    messages.push(ChatMessage {
                        role: role_enum,
                        content,
                        name: None,
                        tool_calls: None,
                        tool_call_id: None,
                    });
                }
            }
        }
        _ => {
            // Fallback: treat as single user message
            messages.push(ChatMessage::user(input.to_string()));
        }
    }

    messages
}

#[tracing::instrument(skip_all, fields(endpoint = "/v1/responses"))]
async fn responses(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<ResponsesApiRequest>,
) -> Response {
    let effective_model_for_auth =
        resolve_effective_model_for_auth(&state, req.model.as_deref()).await;
    let auth_key_id: Option<String> =
        match check_auth_full(&headers, &state, effective_model_for_auth.as_deref()).await {
            AuthResult::NoAuthRequired => None,
            AuthResult::Allowed { key_id, .. } => Some(key_id),
            AuthResult::Unauthorized => {
                return api_error(
                    StatusCode::UNAUTHORIZED,
                    "authentication_error",
                    "Invalid or missing API key",
                );
            }
            AuthResult::RateLimited => {
                return api_error(
                    StatusCode::TOO_MANY_REQUESTS,
                    "rate_limit_error",
                    "Rate limit exceeded for this API key",
                );
            }
            AuthResult::QuotaExceeded => {
                return api_error(
                    StatusCode::TOO_MANY_REQUESTS,
                    "rate_limit_error",
                    "Daily token quota exceeded",
                );
            }
            AuthResult::Forbidden => {
                return api_error(
                    StatusCode::FORBIDDEN,
                    "permission_error",
                    "This API key is not allowed to use the requested model",
                );
            }
        };

    let (_permit, queue_pos) = match acquire_with_tracking(&state).await {
        Some((permit, pos)) => (permit, pos),
        None => return StatusCode::SERVICE_UNAVAILABLE.into_response(),
    };

    let messages = parse_responses_input(&req.input, &req.instructions);

    let stop = match &req.stop {
        Some(serde_json::Value::String(s)) => Some(vec![s.clone()]),
        Some(serde_json::Value::Array(arr)) => Some(
            arr.iter()
                .filter_map(|v| v.as_str().map(|s| s.to_string()))
                .collect(),
        ),
        _ => None,
    };

    let chat_req = ChatRequest {
        model: req.model.clone().unwrap_or_default(),
        messages,
        temperature: req.temperature,
        top_p: req.top_p,
        max_tokens: req.max_output_tokens,
        stream: req.stream.unwrap_or(false),
        stop,
        seed: req.seed,
        tools: req.tools.clone(),
        tool_choice: req.tool_choice.clone(),
        response_format: req.response_format.clone(),
        grammar: req.grammar.clone(),
        reasoning_effort: None,
        min_p: None,
        top_k: None,
        repeat_penalty: None,
        presence_penalty: None,
        frequency_penalty: None,
    };

    let model_id = chat_req.model.clone();

    // Resolve backend (same logic as chat_completions)
    let (backend, resolved_model_id, _tried_models): (Arc<dyn Backend>, String, Vec<String>) = {
        let mgr = state.model_manager.lock().await;

        let mut backend: Option<Arc<dyn Backend>> = None;
        let mut resolved = String::new();

        if let Some(b) = mgr.get(Some(model_id.as_str())) {
            backend = Some(b);
            resolved = loaded_model_id_for_request(&mgr, &model_id);
        }
        if backend.is_none() {
            if let Some(b) = mgr.get(None) {
                resolved = loaded_model_id_for_request(&mgr, &model_id);
                backend = Some(b);
            }
        }

        match backend {
            Some(b) => (b, resolved, vec![]),
            None => {
                return (
                    StatusCode::NOT_FOUND,
                    Json(serde_json::json!({
                        "error": format!("No model loaded for model '{}'", model_id)
                    })),
                )
                    .into_response();
            }
        }
    };

    let backend = maybe_recover_backend(&state, &resolved_model_id, backend).await;
    let mut chat_req = chat_req;
    {
        let profile = {
            let mgr = state.model_manager.lock().await;
            mgr.get_profile(&resolved_model_id)
        };
        let eff = profile.resolve(&state.inference_defaults);
        apply_model_profile_to_chat_request(&mut chat_req, &eff);
    }

    let public_model = public_model_name(
        &model_id,
        &resolved_model_id,
        backend.model_info().map(|i| i.name.clone()),
    );

    if chat_req.stream {
        // Streaming responses API format
        let (tx, rx) = tokio::sync::mpsc::channel::<StreamChunk>(100);
        let model_name = public_model.clone();
        let response_id = format!("resp_{}", uuid::Uuid::new_v4().simple());

        let metrics = state.metrics.clone();
        let api_key_mgr_clone = state.api_key_manager.clone();
        let auth_key_id_clone = auth_key_id.clone();

        tokio::spawn(async move {
            let tx_err = tx.clone();
            if let Err(e) = backend.chat_stream(chat_req, tx).await {
                tracing::error!("Stream error: {}", e);
                let _ = tx_err
                    .send(StreamChunk {
                        done: true,
                        error: Some(e.to_string()),
                        ..Default::default()
                    })
                    .await;
            }
        });

        let stream = async_stream::stream! {
            // Keep semaphore permit & active_requests count alive until stream completes
            let _permit = _permit;
            let mut rx = rx;
            let mut full_text = String::new();
            while let Some(chunk) = rx.recv().await {
                if let Some(ref err_msg) = chunk.error {
                    let err_json = serde_json::json!({
                        "error": {
                            "message": err_msg,
                            "type": "server_error",
                        }
                    });
                    yield Ok::<Event, std::convert::Infallible>(
                        Event::default().data(err_json.to_string())
                    );
                    yield Ok(Event::default().data("[DONE]"));
                    break;
                }
                if chunk.done {
                    if let Some(stats) = &chunk.stats {
                        metrics.record_tokens(&model_name, stats.tokens_prompt, stats.tokens_generated);
                        if let Some(ref key_id) = auth_key_id_clone {
                            if let Some(ref mgr_arc) = api_key_mgr_clone {
                                let mut mgr = mgr_arc.lock().await;
                                if let Some(key) = mgr.get_key(key_id).cloned() {
                                    mgr.record_usage(&key, stats.tokens_prompt as u64, stats.tokens_generated as u64);
                                }
                            }
                        }
                    }

                    // Final response.completed event
                    let json = serde_json::json!({
                        "id": response_id,
                        "object": "response.completed",
                        "created_at": chrono::Utc::now().timestamp(),
                        "model": model_name,
                        "output": [{
                            "type": "message",
                            "role": "assistant",
                            "content": [{"type": "output_text", "text": full_text}],
                        }],
                        "usage": {
                            "input_tokens": chunk.stats.as_ref().map(|s| s.tokens_prompt).unwrap_or(0),
                            "output_tokens": chunk.stats.as_ref().map(|s| s.tokens_generated).unwrap_or(0),
                            "total_tokens": chunk.stats.as_ref().map(|s| s.tokens_prompt + s.tokens_generated).unwrap_or(0),
                        },
                    });
                    yield Ok::<Event, std::convert::Infallible>(
                        Event::default().data(json.to_string())
                    );
                    yield Ok(Event::default().data("[DONE]"));
                    break;
                }
                if chunk.is_reasoning {
                    if !chunk.text.is_empty() {
                        let json = serde_json::json!({
                            "id": response_id,
                            "object": "response.reasoning_text.delta",
                            "delta": chunk.text,
                        });
                        yield Ok::<Event, std::convert::Infallible>(
                            Event::default().data(json.to_string())
                        );
                    }
                    continue;
                }
                if chunk.text.is_empty() {
                    continue;
                }
                full_text.push_str(&chunk.text);
                let json = serde_json::json!({
                    "id": response_id,
                    "object": "response.output_text.delta",
                    "delta": chunk.text,
                });
                yield Ok::<Event, std::convert::Infallible>(
                    Event::default().data(json.to_string())
                );
            }
        };

        Sse::new(stream)
            .keep_alive(KeepAlive::default())
            .into_response()
    } else {
        // Non-streaming responses API
        match backend.chat(chat_req).await {
            Ok(resp) => {
                state.metrics.record_tokens(
                    &resp.model,
                    resp.stats.tokens_prompt,
                    resp.stats.tokens_generated,
                );

                if let Some(ref key_id) = auth_key_id {
                    if let Some(ref mgr_arc) = state.api_key_manager {
                        let mut mgr = mgr_arc.lock().await;
                        if let Some(key) = mgr.get_key(key_id).cloned() {
                            mgr.record_usage(
                                &key,
                                resp.stats.tokens_prompt as u64,
                                resp.stats.tokens_generated as u64,
                            );
                        }
                    }
                }

                record_audit(
                    &state,
                    AuditParams {
                        endpoint: "/v1/responses",
                        method: "POST",
                        status: 200,
                        model: &resp.model,
                        tokens_prompt: resp.stats.tokens_prompt as u64,
                        tokens_generated: resp.stats.tokens_generated as u64,
                        error: None,
                    },
                )
                .await;

                let response_id = format!("resp_{}", uuid::Uuid::new_v4().simple());
                let output_text = resp.message.content.as_text();

                let mut output_items = Vec::new();
                if let Some(ref reasoning) = resp.reasoning_content {
                    if !reasoning.is_empty() {
                        output_items.push(serde_json::json!({
                            "type": "reasoning",
                            "summary": [{"type": "summary_text", "text": reasoning}],
                        }));
                    }
                }
                output_items.push(serde_json::json!({
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": output_text}],
                }));

                let json = serde_json::json!({
                    "id": response_id,
                    "object": "response",
                    "created_at": chrono::Utc::now().timestamp(),
                    "model": public_model,
                    "output": output_items,
                    "output_text": output_text,
                    "usage": {
                        "input_tokens": resp.stats.tokens_prompt,
                        "output_tokens": resp.stats.tokens_generated,
                        "total_tokens": resp.stats.tokens_prompt + resp.stats.tokens_generated,
                    },
                });
                with_queue_headers(&state, queue_pos, Json(json).into_response())
            }
            Err(e) => {
                tracing::error!(
                    "Responses API error with model '{}': {}",
                    resolved_model_id,
                    e
                );

                state
                    .metrics
                    .errors_total
                    .with_label_values(&["/v1/responses", "inference"])
                    .inc();

                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(serde_json::json!({
                        "error": {"message": e.to_string(), "type": "server_error"}
                    })),
                )
                    .into_response()
            }
        }
    }
}

#[tracing::instrument(skip_all, fields(endpoint = "/v1/messages"))]
async fn anthropic_messages(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<crate::anthropic::AnthropicMessagesRequest>,
) -> Response {
    let model_opt = if req.model.is_empty() {
        None
    } else {
        Some(req.model.as_str())
    };
    let effective_model_for_auth = resolve_effective_model_for_auth(&state, model_opt).await;
    let auth_key_id: Option<String> =
        match check_auth_full(&headers, &state, effective_model_for_auth.as_deref()).await {
            AuthResult::NoAuthRequired => None,
            AuthResult::Allowed { key_id, .. } => Some(key_id),
            AuthResult::Unauthorized => {
                return crate::anthropic::anthropic_error(
                    StatusCode::UNAUTHORIZED,
                    "authentication_error",
                    "Invalid or missing API key",
                );
            }
            AuthResult::RateLimited => {
                return crate::anthropic::anthropic_error(
                    StatusCode::TOO_MANY_REQUESTS,
                    "rate_limit_error",
                    "Rate limit exceeded for this API key",
                );
            }
            AuthResult::QuotaExceeded => {
                return crate::anthropic::anthropic_error(
                    StatusCode::TOO_MANY_REQUESTS,
                    "rate_limit_error",
                    "Daily token quota exceeded",
                );
            }
            AuthResult::Forbidden => {
                return crate::anthropic::anthropic_error(
                    StatusCode::FORBIDDEN,
                    "permission_error",
                    "This API key is not allowed to use the requested model",
                );
            }
        };

    let (_permit, queue_pos) = match acquire_with_tracking(&state).await {
        Some((permit, pos)) => (permit, pos),
        None => {
            return crate::anthropic::anthropic_error(
                StatusCode::SERVICE_UNAVAILABLE,
                "overloaded_error",
                "Server is currently overloaded",
            );
        }
    };

    let mut chat_req = crate::anthropic::anthropic_to_chat_request(&req);
    let model_id = chat_req.model.clone();

    let (backend, resolved_model_id): (Arc<dyn Backend>, String) = {
        let mgr = state.model_manager.lock().await;
        let mut backend: Option<Arc<dyn Backend>> = None;
        let mut resolved = String::new();

        if let Some(b) = mgr.get(Some(model_id.as_str())) {
            backend = Some(b);
            resolved = loaded_model_id_for_request(&mgr, &model_id);
        }
        if backend.is_none() {
            if let Some(b) = mgr.get(None) {
                resolved = loaded_model_id_for_request(&mgr, &model_id);
                backend = Some(b);
            }
        }

        match backend {
            Some(b) => (b, resolved),
            None => {
                return crate::anthropic::anthropic_error(
                    StatusCode::NOT_FOUND,
                    "not_found_error",
                    &format!("No model loaded for model '{}'", model_id),
                );
            }
        }
    };

    let backend = maybe_recover_backend(&state, &resolved_model_id, backend).await;
    {
        let profile = {
            let mgr = state.model_manager.lock().await;
            mgr.get_profile(&resolved_model_id)
        };
        let eff = profile.resolve(&state.inference_defaults);
        apply_model_profile_to_chat_request(&mut chat_req, &eff);
    }

    let public_model = public_model_name(
        &model_id,
        &resolved_model_id,
        backend.model_info().map(|i| i.name.clone()),
    );
    let msg_id = format!("msg_{}", uuid::Uuid::new_v4().simple());

    if chat_req.stream {
        let (tx, rx) = tokio::sync::mpsc::channel::<StreamChunk>(100);
        let model_name = public_model.clone();
        let metrics = state.metrics.clone();
        let api_key_mgr_clone = state.api_key_manager.clone();
        let auth_key_id_clone = auth_key_id.clone();

        tokio::spawn(async move {
            let tx_err = tx.clone();
            if let Err(e) = backend.chat_stream(chat_req, tx).await {
                tracing::error!("Anthropic stream error: {}", e);
                let _ = tx_err
                    .send(StreamChunk {
                        done: true,
                        error: Some(e.to_string()),
                        ..Default::default()
                    })
                    .await;
            }
        });

        let stream = async_stream::stream! {
            let _permit = _permit;
            let mut rx = rx;

            let msg_start = serde_json::json!({
                "type": "message_start",
                "message": {
                    "id": msg_id,
                    "type": "message",
                    "role": "assistant",
                    "model": model_name,
                    "content": [],
                    "stop_reason": null,
                    "stop_sequence": null,
                    "usage": { "input_tokens": 0, "output_tokens": 0 }
                }
            });
            yield Ok::<Event, std::convert::Infallible>(
                Event::default().event("message_start").data(msg_start.to_string())
            );

            // Track currently open content block: 0=none, 1=thinking, 2=text, 3=tool_use
            let mut active_kind: u8 = 0;
            let mut block_index: usize = 0;
            let mut has_open_block = false;
            let mut saw_tool_calls = false;
            let mut active_tool_idx: Option<u64> = None;

            while let Some(chunk) = rx.recv().await {
                if let Some(ref err_msg) = chunk.error {
                    let err_json = serde_json::json!({
                        "type": "error",
                        "error": {
                            "type": "api_error",
                            "message": err_msg,
                        }
                    });
                    yield Ok::<Event, std::convert::Infallible>(
                        Event::default().event("error").data(err_json.to_string())
                    );
                    break;
                }

                if chunk.done {
                    if has_open_block {
                        let stop = serde_json::json!({
                            "type": "content_block_stop",
                            "index": block_index,
                        });
                        yield Ok::<Event, std::convert::Infallible>(
                            Event::default().event("content_block_stop").data(stop.to_string())
                        );
                    }

                    let input_tokens = chunk.stats.as_ref().map(|s| s.tokens_prompt).unwrap_or(0);
                    let output_tokens = chunk.stats.as_ref().map(|s| s.tokens_generated).unwrap_or(0);
                    if let Some(stats) = &chunk.stats {
                        metrics.record_tokens(&model_name, stats.tokens_prompt, stats.tokens_generated);
                        if let Some(ref key_id) = auth_key_id_clone {
                            if let Some(ref mgr_arc) = api_key_mgr_clone {
                                let mut mgr = mgr_arc.lock().await;
                                if let Some(key) = mgr.get_key(key_id).cloned() {
                                    mgr.record_usage(
                                        &key,
                                        stats.tokens_prompt as u64,
                                        stats.tokens_generated as u64,
                                    );
                                }
                            }
                        }
                    }

                    let stop_reason = crate::anthropic::map_stop_reason(
                        chunk.finish_reason.as_deref(),
                        saw_tool_calls,
                        chunk.stop_reason.is_some(),
                    );
                    let delta = serde_json::json!({
                        "type": "message_delta",
                        "delta": {
                            "stop_reason": stop_reason,
                            "stop_sequence": chunk.stop_reason,
                        },
                        "usage": {
                            "input_tokens": input_tokens,
                            "output_tokens": output_tokens,
                        }
                    });
                    yield Ok::<Event, std::convert::Infallible>(
                        Event::default().event("message_delta").data(delta.to_string())
                    );
                    let stop_msg = serde_json::json!({ "type": "message_stop" });
                    yield Ok::<Event, std::convert::Infallible>(
                        Event::default().event("message_stop").data(stop_msg.to_string())
                    );
                    break;
                }

                if let Some(ref tc_val) = chunk.tool_calls_delta {
                    if let Some(arr) = tc_val.as_array() {
                        for item in arr {
                            saw_tool_calls = true;
                            let idx = item.get("index").and_then(|v| v.as_u64()).unwrap_or(0);
                            if active_kind != 3 || active_tool_idx != Some(idx) {
                                if has_open_block {
                                    let stop = serde_json::json!({
                                        "type": "content_block_stop",
                                        "index": block_index,
                                    });
                                    yield Ok::<Event, std::convert::Infallible>(
                                        Event::default()
                                            .event("content_block_stop")
                                            .data(stop.to_string())
                                    );
                                    block_index += 1;
                                }
                                let tool_id = item
                                    .get("id")
                                    .and_then(|v| v.as_str())
                                    .map(String::from)
                                    .unwrap_or_else(|| format!("toolu_{}", idx));
                                let tool_name = item
                                    .get("function")
                                    .and_then(|f| f.get("name"))
                                    .and_then(|v| v.as_str())
                                    .unwrap_or("");
                                let start = serde_json::json!({
                                    "type": "content_block_start",
                                    "index": block_index,
                                    "content_block": {
                                        "type": "tool_use",
                                        "id": tool_id,
                                        "name": tool_name,
                                        "input": {}
                                    }
                                });
                                yield Ok::<Event, std::convert::Infallible>(
                                    Event::default()
                                        .event("content_block_start")
                                        .data(start.to_string())
                                );
                                active_kind = 3;
                                active_tool_idx = Some(idx);
                                has_open_block = true;
                            }
                            if let Some(args) = item
                                .get("function")
                                .and_then(|f| f.get("arguments"))
                                .and_then(|v| v.as_str())
                            {
                                if !args.is_empty() {
                                    let delta = serde_json::json!({
                                        "type": "content_block_delta",
                                        "index": block_index,
                                        "delta": {
                                            "type": "input_json_delta",
                                            "partial_json": args,
                                        }
                                    });
                                    yield Ok::<Event, std::convert::Infallible>(
                                        Event::default()
                                            .event("content_block_delta")
                                            .data(delta.to_string())
                                    );
                                }
                            }
                        }
                    }
                    continue;
                }

                if chunk.text.is_empty() {
                    continue;
                }

                if chunk.is_reasoning {
                    if active_kind != 1 {
                        if has_open_block {
                            let stop = serde_json::json!({
                                "type": "content_block_stop",
                                "index": block_index,
                            });
                            yield Ok::<Event, std::convert::Infallible>(
                                Event::default()
                                    .event("content_block_stop")
                                    .data(stop.to_string())
                            );
                            block_index += 1;
                        }
                        let start = serde_json::json!({
                            "type": "content_block_start",
                            "index": block_index,
                            "content_block": { "type": "thinking", "thinking": "" }
                        });
                        yield Ok::<Event, std::convert::Infallible>(
                            Event::default()
                                .event("content_block_start")
                                .data(start.to_string())
                        );
                        active_kind = 1;
                        has_open_block = true;
                    }
                    let delta = serde_json::json!({
                        "type": "content_block_delta",
                        "index": block_index,
                        "delta": {
                            "type": "thinking_delta",
                            "thinking": chunk.text,
                        }
                    });
                    yield Ok::<Event, std::convert::Infallible>(
                        Event::default()
                            .event("content_block_delta")
                            .data(delta.to_string())
                    );
                } else {
                    if active_kind != 2 {
                        if has_open_block {
                            let stop = serde_json::json!({
                                "type": "content_block_stop",
                                "index": block_index,
                            });
                            yield Ok::<Event, std::convert::Infallible>(
                                Event::default()
                                    .event("content_block_stop")
                                    .data(stop.to_string())
                            );
                            block_index += 1;
                        }
                        let start = serde_json::json!({
                            "type": "content_block_start",
                            "index": block_index,
                            "content_block": { "type": "text", "text": "" }
                        });
                        yield Ok::<Event, std::convert::Infallible>(
                            Event::default()
                                .event("content_block_start")
                                .data(start.to_string())
                        );
                        active_kind = 2;
                        has_open_block = true;
                    }
                    let delta = serde_json::json!({
                        "type": "content_block_delta",
                        "index": block_index,
                        "delta": {
                            "type": "text_delta",
                            "text": chunk.text,
                        }
                    });
                    yield Ok::<Event, std::convert::Infallible>(
                        Event::default()
                            .event("content_block_delta")
                            .data(delta.to_string())
                    );
                }
            }
        };

        Sse::new(stream)
            .keep_alive(KeepAlive::default())
            .into_response()
    } else {
        match backend.chat(chat_req).await {
            Ok(resp) => {
                state.metrics.record_tokens(
                    &public_model,
                    resp.stats.tokens_prompt,
                    resp.stats.tokens_generated,
                );
                if let Some(ref key_id) = auth_key_id {
                    if let Some(ref mgr_arc) = state.api_key_manager {
                        let mut mgr = mgr_arc.lock().await;
                        if let Some(key) = mgr.get_key(key_id).cloned() {
                            mgr.record_usage(
                                &key,
                                resp.stats.tokens_prompt as u64,
                                resp.stats.tokens_generated as u64,
                            );
                        }
                    }
                }
                let json =
                    crate::anthropic::build_anthropic_response(&msg_id, &public_model, &resp);
                with_queue_headers(&state, queue_pos, Json(json).into_response())
            }
            Err(e) => {
                tracing::error!(
                    "Anthropic Messages API error with model '{}': {}",
                    resolved_model_id,
                    e
                );
                state
                    .metrics
                    .errors_total
                    .with_label_values(&["/v1/messages", "inference"])
                    .inc();
                crate::anthropic::anthropic_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "api_error",
                    &e.to_string(),
                )
            }
        }
    }
}

#[tracing::instrument(skip_all, fields(endpoint = "/mcp"))]
async fn mcp_endpoint(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<crate::mcp::JsonRpcRequest>,
) -> Response {
    match check_auth_full(&headers, &state, None).await {
        AuthResult::NoAuthRequired | AuthResult::Allowed { .. } => {}
        AuthResult::Unauthorized => {
            return api_error(
                StatusCode::UNAUTHORIZED,
                "authentication_error",
                "Invalid or missing API key",
            );
        }
        AuthResult::RateLimited | AuthResult::QuotaExceeded => {
            return api_error(
                StatusCode::TOO_MANY_REQUESTS,
                "rate_limit_error",
                "Rate limit exceeded for this API key",
            );
        }
        AuthResult::Forbidden => {
            return api_error(StatusCode::FORBIDDEN, "permission_error", "Forbidden");
        }
    }

    let ctx = crate::mcp::McpContext::InProcess {
        model_manager: state.model_manager.clone(),
        inference_defaults: state.inference_defaults.clone(),
        auto_install_deps: state.auto_install_deps,
    };

    match crate::mcp::handle_mcp_request(req, &ctx).await {
        Some(resp) => Json(resp).into_response(),
        None => StatusCode::ACCEPTED.into_response(),
    }
}

#[tracing::instrument(skip_all, fields(endpoint = "/v1/messages/count_tokens"))]
async fn anthropic_count_tokens(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<crate::anthropic::AnthropicMessagesRequest>,
) -> Response {
    let effective_model_for_auth =
        resolve_effective_model_for_auth(&state, Some(req.model.as_str())).await;
    match check_auth_full(&headers, &state, effective_model_for_auth.as_deref()).await {
        AuthResult::NoAuthRequired | AuthResult::Allowed { .. } => {}
        AuthResult::Unauthorized => {
            return crate::anthropic::anthropic_error(
                StatusCode::UNAUTHORIZED,
                "authentication_error",
                "Invalid or missing API key",
            );
        }
        AuthResult::RateLimited | AuthResult::QuotaExceeded => {
            return crate::anthropic::anthropic_error(
                StatusCode::TOO_MANY_REQUESTS,
                "rate_limit_error",
                "Rate limit or quota exceeded",
            );
        }
        AuthResult::Forbidden => {
            return crate::anthropic::anthropic_error(
                StatusCode::FORBIDDEN,
                "permission_error",
                "Model not allowed for this API key",
            );
        }
    }

    let backend = {
        let mgr = state.model_manager.lock().await;
        mgr.get(Some(req.model.as_str())).or_else(|| mgr.get(None))
    };

    let Some(backend) = backend else {
        return crate::anthropic::anthropic_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "api_error",
            "No model loaded",
        );
    };

    let chat_req = crate::anthropic::anthropic_to_chat_request(&req);
    let mut text = String::new();
    for msg in &chat_req.messages {
        text.push_str(&msg.role.to_string());
        text.push_str(": ");
        text.push_str(&msg.content.as_text());
        text.push('\n');
    }
    if let Some(ref tools) = chat_req.tools {
        text.push_str(&tools.to_string());
    }

    match backend
        .tokenize(TokenizeRequest {
            text,
            detokenize: false,
        })
        .await
    {
        Ok(resp) => Json(serde_json::json!({ "input_tokens": resp.count })).into_response(),
        Err(e) => crate::anthropic::anthropic_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "api_error",
            &e.to_string(),
        ),
    }
}

#[tracing::instrument(skip_all, fields(endpoint = "/v1/systemone"))]
async fn systemone(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<serde_json::Value>,
) -> Response {
    let model_for_auth = body.get("model").and_then(|v| v.as_str());
    let effective_model_for_auth = resolve_effective_model_for_auth(&state, model_for_auth).await;
    match check_auth_full(&headers, &state, effective_model_for_auth.as_deref()).await {
        AuthResult::NoAuthRequired | AuthResult::Allowed { .. } => {}
        AuthResult::Unauthorized => {
            return api_error(
                StatusCode::UNAUTHORIZED,
                "authentication_error",
                "Invalid or missing API key",
            );
        }
        AuthResult::RateLimited => {
            return api_error(
                StatusCode::TOO_MANY_REQUESTS,
                "rate_limit_error",
                "Rate limit exceeded",
            );
        }
        AuthResult::QuotaExceeded => {
            return api_error(
                StatusCode::TOO_MANY_REQUESTS,
                "rate_limit_error",
                "Daily token quota exceeded",
            );
        }
        AuthResult::Forbidden => {
            return api_error(
                StatusCode::FORBIDDEN,
                "permission_error",
                "Model not allowed for this API key",
            );
        }
    }

    let (_permit, queue_pos) = match acquire_with_tracking_timeout(&state, SYSTEMONE_QUEUE_WAIT)
        .await
    {
        Ok((permit, pos)) => (permit, pos),
        Err(QueueAcquireError::TimedOut) => {
            return (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(serde_json::json!({
                    "error": {
                        "message": "Server busy: waited too long for an inference slot (try again or reduce load on chat endpoints)",
                        "type": "server_busy",
                    }
                })),
            )
                .into_response();
        }
        Err(QueueAcquireError::Closed) => return StatusCode::SERVICE_UNAVAILABLE.into_response(),
    };

    let model_id = body
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();

    let (backend, loaded_id) = {
        let mgr = state.model_manager.lock().await;
        let loaded_id = if model_id.is_empty() {
            mgr.default_id().map(|s| s.to_string())
        } else {
            mgr.resolve_id(&model_id)
        };
        let Some(resolved_id) = loaded_id else {
            return (
                StatusCode::NOT_FOUND,
                Json(serde_json::json!({
                    "error": {
                        "message": format!("Model '{}' is not loaded", model_id),
                        "type": "model_not_found",
                    }
                })),
            )
                .into_response();
        };
        let Some(backend) = mgr.get(Some(resolved_id.as_str())) else {
            return (
                StatusCode::NOT_FOUND,
                Json(serde_json::json!({"error": "No model loaded"})),
            )
                .into_response();
        };
        (backend, resolved_id)
    };

    let public_model = public_model_name(
        &model_id,
        &loaded_id,
        backend.model_info().map(|i| i.name.clone()),
    );

    match backend.systemone(&body).await {
        Ok(mut resp) => {
            set_json_model_field(&mut resp, &public_model);
            with_queue_headers(&state, queue_pos, Json(resp).into_response())
        }
        Err(e) => (
            StatusCode::BAD_GATEWAY,
            Json(serde_json::json!({"error": e.to_string()})),
        )
            .into_response(),
    }
}

#[tracing::instrument(skip_all, fields(endpoint = "/v1/embeddings"))]
async fn embeddings(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<EmbeddingsApiRequest>,
) -> Response {
    let effective_model_for_auth =
        resolve_effective_model_for_auth(&state, req.model.as_deref()).await;
    let auth_key_id: Option<String> =
        match check_auth_full(&headers, &state, effective_model_for_auth.as_deref()).await {
            AuthResult::NoAuthRequired => None,
            AuthResult::Allowed { key_id, .. } => Some(key_id),
            AuthResult::Unauthorized => {
                return api_error(
                    StatusCode::UNAUTHORIZED,
                    "authentication_error",
                    "Invalid or missing API key",
                );
            }
            AuthResult::RateLimited => {
                return api_error(
                    StatusCode::TOO_MANY_REQUESTS,
                    "rate_limit_error",
                    "Rate limit exceeded",
                );
            }
            AuthResult::QuotaExceeded => {
                return api_error(
                    StatusCode::TOO_MANY_REQUESTS,
                    "rate_limit_error",
                    "Daily token quota exceeded",
                );
            }
            AuthResult::Forbidden => {
                return api_error(
                    StatusCode::FORBIDDEN,
                    "permission_error",
                    "Model not allowed for this API key",
                );
            }
        };

    let (_permit, queue_pos) = match acquire_with_tracking(&state).await {
        Some((permit, pos)) => (permit, pos),
        None => return StatusCode::SERVICE_UNAVAILABLE.into_response(),
    };

    let model_id = req.model.clone().unwrap_or_default();

    // Resolve backend Arc under a SHORT lock, then release it so inference
    // never blocks other requests on the model manager mutex.
    let (backend, resolved_model_id) = {
        let mgr = state.model_manager.lock().await;

        // Try the requested model first, then fall back to the default.
        let backend = mgr.get(Some(model_id.as_str())).or_else(|| mgr.get(None));

        match backend {
            Some(b) => {
                let resolved = loaded_model_id_for_request(&mgr, &model_id);
                if model_id != resolved && !model_id.is_empty() {
                    tracing::warn!(
                        "Embeddings: requested model '{}' not loaded; serving default '{}'",
                        model_id,
                        resolved
                    );
                }
                (b, resolved)
            }
            None => {
                let available: Vec<_> = mgr.list().iter().map(|m| m.id.clone()).collect();
                return (
                    StatusCode::NOT_FOUND,
                    Json(serde_json::json!({
                        "error": format!("No model loaded. Requested: '{}'. Available models: {:?}",
                            model_id, available)
                    })),
                )
                    .into_response();
            }
        }
    };
    // model_manager lock is now released — inference below runs lock-free.

    let embedding_input = match &req.input {
        serde_json::Value::String(s) => athenas_inference::EmbeddingInput::Single(s.clone()),
        serde_json::Value::Array(arr) => {
            let strings: Vec<String> = arr
                .iter()
                .filter_map(|v| v.as_str().map(|s| s.to_string()))
                .collect();
            if strings.is_empty() {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(serde_json::json!({"error": "Input array must not be empty"})),
                )
                    .into_response();
            }
            athenas_inference::EmbeddingInput::Batch(strings)
        }
        _ => {
            return (
                StatusCode::BAD_REQUEST,
                Json(serde_json::json!({"error": "Input must be a string or array of strings"})),
            )
                .into_response();
        }
    };

    let public_model = public_model_name(
        &model_id,
        &resolved_model_id,
        backend.model_info().map(|i| i.name.clone()),
    );

    let emb_req = EmbeddingRequest {
        model: public_model.clone(),
        input: embedding_input,
        encoding_format: req.encoding_format.unwrap_or_else(|| "float".to_string()),
    };

    match backend.embeddings(emb_req).await {
        Ok(mut resp) => {
            resp.model = public_model;
            state
                .metrics
                .record_tokens(&resolved_model_id, resp.usage.prompt_tokens, 0);

            // Record token usage for API key
            if let Some(ref key_id) = auth_key_id {
                if let Some(ref mgr_arc) = state.api_key_manager {
                    let mut mgr = mgr_arc.lock().await;
                    if let Some(key) = mgr.get_key(key_id).cloned() {
                        mgr.record_usage(&key, resp.usage.prompt_tokens as u64, 0);
                    }
                }
            }

            with_queue_headers(&state, queue_pos, Json(resp).into_response())
        }
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({"error": e.to_string()})),
        )
            .into_response(),
    }
}

// ─── Multi-tenant API Key Management ───

#[derive(Debug, Deserialize)]
struct CreateKeyRequest {
    name: String,
    #[serde(default = "default_rate_limit")]
    rate_limit_per_minute: u32,
    #[serde(default = "default_token_limit")]
    daily_token_limit: u64,
    #[serde(default)]
    allowed_models: Vec<String>,
    metadata: Option<serde_json::Value>,
    #[serde(default)]
    is_admin: bool,
}

fn default_rate_limit() -> u32 {
    60
}

fn default_token_limit() -> u64 {
    0 // 0 = unlimited
}

async fn create_api_key(
    State(state): State<AppState>,
    headers: HeaderMap,
    ConnectInfo(addr): ConnectInfo<std::net::SocketAddr>,
    Json(req): Json<CreateKeyRequest>,
) -> Response {
    if let Some(err_resp) = check_auth_for_key_mgmt(
        &headers,
        &state,
        client_ip_from_req(&headers, &state, &addr),
    )
    .await
    .into_error_response()
    {
        return err_resp;
    }

    let mgr_arc = match &state.api_key_manager {
        Some(m) => m,
        None => {
            return api_error(
                StatusCode::NOT_IMPLEMENTED,
                "invalid_request_error",
                "Multi-tenant API keys not enabled",
            );
        }
    };

    let mut mgr = mgr_arc.lock().await;
    let key = mgr.create_key_with_admin(
        &req.name,
        req.rate_limit_per_minute,
        req.daily_token_limit,
        req.allowed_models,
        req.metadata,
        req.is_admin,
    );
    Json(key).into_response()
}

async fn list_api_keys(
    State(state): State<AppState>,
    headers: HeaderMap,
    ConnectInfo(addr): ConnectInfo<std::net::SocketAddr>,
) -> Response {
    if let Some(err_resp) = check_auth_for_key_mgmt(
        &headers,
        &state,
        client_ip_from_req(&headers, &state, &addr),
    )
    .await
    .into_error_response()
    {
        return err_resp;
    }

    let mgr_arc = match &state.api_key_manager {
        Some(m) => m,
        None => {
            return api_error(
                StatusCode::NOT_IMPLEMENTED,
                "invalid_request_error",
                "Multi-tenant API keys not enabled",
            );
        }
    };

    let mgr = mgr_arc.lock().await;
    let keys: Vec<serde_json::Value> = mgr
        .list_keys()
        .iter()
        .map(|k| {
            let usage = mgr.get_usage(&k.key_id);
            let (requests, tokens_prompt, tokens_generated, tokens_total, usage_date) =
                if let Some((_, u)) = usage {
                    (
                        u.requests,
                        u.tokens_prompt,
                        u.tokens_generated,
                        u.tokens_total(),
                        u.date.clone(),
                    )
                } else {
                    (0u64, 0u64, 0u64, 0u64, String::new())
                };
            let rate_limit_remaining = mgr.rate_limit_remaining(k);
            serde_json::json!({
                "key_id": k.key_id,
                "api_key": mask_api_key(&k.api_key),
                "name": k.name,
                "created_at": k.created_at,
                "expires_at": k.expires_at,
                "active": k.active,
                "is_admin": k.is_admin,
                "rate_limit_per_minute": k.rate_limit_per_minute,
                "daily_token_limit": k.daily_token_limit,
                "allowed_models": k.allowed_models,
                "metadata": k.metadata,
                "usage": {
                    "date": usage_date,
                    "requests": requests,
                    "tokens_prompt": tokens_prompt,
                    "tokens_generated": tokens_generated,
                    "tokens_total": tokens_total,
                    "rate_limit_remaining": rate_limit_remaining,
                },
            })
        })
        .collect();
    Json(serde_json::json!({"keys": keys})).into_response()
}

async fn get_api_key(
    State(state): State<AppState>,
    headers: HeaderMap,
    ConnectInfo(addr): ConnectInfo<std::net::SocketAddr>,
    Path(id): Path<String>,
) -> Response {
    if let Some(err_resp) = check_auth_for_key_mgmt(
        &headers,
        &state,
        client_ip_from_req(&headers, &state, &addr),
    )
    .await
    .into_error_response()
    {
        return err_resp;
    }

    let mgr_arc = match &state.api_key_manager {
        Some(m) => m,
        None => return StatusCode::NOT_IMPLEMENTED.into_response(),
    };

    let mgr = mgr_arc.lock().await;
    match mgr.get_key(&id) {
        Some(key) => Json(serde_json::json!({
            "key_id": key.key_id,
            "api_key": mask_api_key(&key.api_key),
            "name": key.name,
            "created_at": key.created_at,
            "expires_at": key.expires_at,
            "active": key.active,
            "is_admin": key.is_admin,
            "rate_limit_per_minute": key.rate_limit_per_minute,
            "daily_token_limit": key.daily_token_limit,
            "allowed_models": key.allowed_models,
            "metadata": key.metadata,
        }))
        .into_response(),
        None => api_error(
            StatusCode::NOT_FOUND,
            "invalid_request_error",
            "Key not found",
        ),
    }
}

async fn delete_api_key(
    State(state): State<AppState>,
    headers: HeaderMap,
    ConnectInfo(addr): ConnectInfo<std::net::SocketAddr>,
    Path(id): Path<String>,
) -> Response {
    if let Some(err_resp) = check_auth_for_key_mgmt(
        &headers,
        &state,
        client_ip_from_req(&headers, &state, &addr),
    )
    .await
    .into_error_response()
    {
        return err_resp;
    }

    let mgr_arc = match &state.api_key_manager {
        Some(m) => m,
        None => return StatusCode::NOT_IMPLEMENTED.into_response(),
    };

    let mut mgr = mgr_arc.lock().await;
    if mgr.delete_key(&id) {
        Json(serde_json::json!({"status": "deleted", "key_id": id})).into_response()
    } else {
        api_error(
            StatusCode::NOT_FOUND,
            "invalid_request_error",
            "Key not found",
        )
    }
}

async fn revoke_api_key(
    State(state): State<AppState>,
    headers: HeaderMap,
    ConnectInfo(addr): ConnectInfo<std::net::SocketAddr>,
    Path(id): Path<String>,
) -> Response {
    if let Some(err_resp) = check_auth_for_key_mgmt(
        &headers,
        &state,
        client_ip_from_req(&headers, &state, &addr),
    )
    .await
    .into_error_response()
    {
        return err_resp;
    }

    let mgr_arc = match &state.api_key_manager {
        Some(m) => m,
        None => return StatusCode::NOT_IMPLEMENTED.into_response(),
    };

    let mut mgr = mgr_arc.lock().await;
    if mgr.revoke_key(&id) {
        Json(serde_json::json!({"status": "revoked", "key_id": id})).into_response()
    } else {
        api_error(
            StatusCode::NOT_FOUND,
            "invalid_request_error",
            "Key not found",
        )
    }
}

async fn get_api_key_usage(
    State(state): State<AppState>,
    headers: HeaderMap,
    ConnectInfo(addr): ConnectInfo<std::net::SocketAddr>,
    Path(id): Path<String>,
) -> Response {
    if let Some(err_resp) = check_auth_for_key_mgmt(
        &headers,
        &state,
        client_ip_from_req(&headers, &state, &addr),
    )
    .await
    .into_error_response()
    {
        return err_resp;
    }

    let mgr_arc = match &state.api_key_manager {
        Some(m) => m,
        None => return StatusCode::NOT_IMPLEMENTED.into_response(),
    };

    let mgr = mgr_arc.lock().await;
    match mgr.get_usage(&id) {
        Some((key, usage)) => {
            let remaining = mgr.rate_limit_remaining(key);
            Json(serde_json::json!({
                "key_id": key.key_id,
                "name": key.name,
                "date": usage.date,
                "requests": usage.requests,
                "tokens_prompt": usage.tokens_prompt,
                "tokens_generated": usage.tokens_generated,
                "tokens_total": usage.tokens_total(),
                "daily_token_limit": key.daily_token_limit,
                "rate_limit_per_minute": key.rate_limit_per_minute,
                "rate_limit_remaining": remaining,
            }))
            .into_response()
        }
        None => (
            StatusCode::NOT_FOUND,
            Json(serde_json::json!({"error": "Key not found"})),
        )
            .into_response(),
    }
}

// ─── Model Routing & Fallback Chains ───

#[derive(Debug, Deserialize)]
struct CreateAliasRequest {
    alias: String,
    target: String,
}

async fn create_alias(
    State(state): State<AppState>,
    headers: HeaderMap,
    ConnectInfo(addr): ConnectInfo<std::net::SocketAddr>,
    Json(req): Json<CreateAliasRequest>,
) -> Response {
    if let Some(err_resp) = check_auth_for_key_mgmt(
        &headers,
        &state,
        client_ip_from_req(&headers, &state, &addr),
    )
    .await
    .into_error_response()
    {
        return err_resp;
    }

    let router_arc = match &state.model_router {
        Some(r) => r,
        None => return StatusCode::NOT_IMPLEMENTED.into_response(),
    };

    let mut router = router_arc.lock().await;
    router.add_alias(&req.alias, &req.target);
    Json(serde_json::json!({"status": "created", "alias": req.alias, "target": req.target}))
        .into_response()
}

async fn list_aliases(
    State(state): State<AppState>,
    headers: HeaderMap,
    ConnectInfo(addr): ConnectInfo<std::net::SocketAddr>,
) -> Response {
    if !check_auth_any(
        &headers,
        &state,
        client_ip_from_req(&headers, &state, &addr),
    )
    .await
    {
        return StatusCode::UNAUTHORIZED.into_response();
    }

    let router_arc = match &state.model_router {
        Some(r) => r,
        None => return StatusCode::NOT_IMPLEMENTED.into_response(),
    };

    let router = router_arc.lock().await;
    let aliases: Vec<serde_json::Value> = router
        .list_aliases()
        .iter()
        .map(|(a, t)| serde_json::json!({"alias": a, "target": t}))
        .collect();
    Json(serde_json::json!({"aliases": aliases})).into_response()
}

#[derive(Debug, Deserialize)]
struct CreateChainRequest {
    primary: String,
    fallbacks: Vec<String>,
    max_retries: Option<u32>,
    timeout_secs: Option<u64>,
}

async fn create_chain(
    State(state): State<AppState>,
    headers: HeaderMap,
    ConnectInfo(addr): ConnectInfo<std::net::SocketAddr>,
    Json(req): Json<CreateChainRequest>,
) -> Response {
    if let Some(err_resp) = check_auth_for_key_mgmt(
        &headers,
        &state,
        client_ip_from_req(&headers, &state, &addr),
    )
    .await
    .into_error_response()
    {
        return err_resp;
    }

    let router_arc = match &state.model_router {
        Some(r) => r,
        None => return StatusCode::NOT_IMPLEMENTED.into_response(),
    };

    let mut router = router_arc.lock().await;
    let chain = crate::model_router::FallbackChain {
        primary: req.primary.clone(),
        fallbacks: req.fallbacks.clone(),
        max_retries: req.max_retries.unwrap_or(1),
        timeout_secs: req.timeout_secs.unwrap_or(0),
    };
    router.add_chain(chain);
    Json(serde_json::json!({
        "status": "created",
        "primary": req.primary,
        "fallbacks": req.fallbacks,
    }))
    .into_response()
}

async fn list_chains(
    State(state): State<AppState>,
    headers: HeaderMap,
    ConnectInfo(addr): ConnectInfo<std::net::SocketAddr>,
) -> Response {
    if !check_auth_any(
        &headers,
        &state,
        client_ip_from_req(&headers, &state, &addr),
    )
    .await
    {
        return StatusCode::UNAUTHORIZED.into_response();
    }

    let router_arc = match &state.model_router {
        Some(r) => r,
        None => return StatusCode::NOT_IMPLEMENTED.into_response(),
    };

    let router = router_arc.lock().await;
    let chains = router.list_chains();
    Json(serde_json::json!({"chains": chains})).into_response()
}

async fn routing_health(
    State(state): State<AppState>,
    headers: HeaderMap,
    ConnectInfo(addr): ConnectInfo<std::net::SocketAddr>,
) -> Response {
    if !check_auth_any(
        &headers,
        &state,
        client_ip_from_req(&headers, &state, &addr),
    )
    .await
    {
        return StatusCode::UNAUTHORIZED.into_response();
    }

    let router_arc = match &state.model_router {
        Some(r) => r,
        None => return StatusCode::NOT_IMPLEMENTED.into_response(),
    };

    let router = router_arc.lock().await;
    let health = router.health_status();
    Json(serde_json::json!({"models": health})).into_response()
}

// ─── Audit Logging ───

/// Parameters for recording an audit entry.
struct AuditParams<'a> {
    endpoint: &'a str,
    method: &'a str,
    status: u16,
    model: &'a str,
    tokens_prompt: u64,
    tokens_generated: u64,
    error: Option<&'a str>,
}

/// Helper to record an audit entry if the audit logger is enabled.
async fn record_audit(state: &AppState, params: AuditParams<'_>) {
    if let Some(ref logger_arc) = state.audit_logger {
        let entry = AuditEntry {
            id: format!("audit_{}", &uuid::Uuid::new_v4().to_string()[..12]),
            timestamp: chrono::Utc::now(),
            endpoint: params.endpoint.to_string(),
            method: params.method.to_string(),
            status: params.status,
            key_id: None,
            key_name: None,
            model: if params.model.is_empty() {
                None
            } else {
                Some(params.model.to_string())
            },
            tokens_prompt: params.tokens_prompt,
            tokens_generated: params.tokens_generated,
            latency_ms: 0,
            client_ip: None,
            user_agent: None,
            error: params.error.map(|e| e.to_string()),
            request_id: None,
        };
        let mut logger = logger_arc.lock().await;
        logger.record(entry);
    }
}

#[derive(Debug, Deserialize)]
struct AuditQueryParams {
    limit: Option<usize>,
    key_id: Option<String>,
    endpoint: Option<String>,
    min_status: Option<u16>,
}

async fn query_audit_logs(
    State(state): State<AppState>,
    headers: HeaderMap,
    ConnectInfo(addr): ConnectInfo<std::net::SocketAddr>,
    axum::extract::Query(params): axum::extract::Query<AuditQueryParams>,
) -> Response {
    if let Some(err_resp) = check_auth_for_key_mgmt(
        &headers,
        &state,
        client_ip_from_req(&headers, &state, &addr),
    )
    .await
    .into_error_response()
    {
        return err_resp;
    }

    let logger_arc = match &state.audit_logger {
        Some(l) => l,
        None => return StatusCode::NOT_IMPLEMENTED.into_response(),
    };

    let logger = logger_arc.lock().await;
    let entries = logger.query(
        params.limit.unwrap_or(100),
        params.key_id.as_deref(),
        params.endpoint.as_deref(),
        params.min_status,
    );
    Json(serde_json::json!({"logs": entries, "count": entries.len()})).into_response()
}

async fn audit_stats(
    State(state): State<AppState>,
    headers: HeaderMap,
    ConnectInfo(addr): ConnectInfo<std::net::SocketAddr>,
) -> Response {
    if let Some(err_resp) = check_auth_for_key_mgmt(
        &headers,
        &state,
        client_ip_from_req(&headers, &state, &addr),
    )
    .await
    .into_error_response()
    {
        return err_resp;
    }

    let logger_arc = match &state.audit_logger {
        Some(l) => l,
        None => return StatusCode::NOT_IMPLEMENTED.into_response(),
    };

    let logger = logger_arc.lock().await;
    let stats = logger.stats();
    Json(stats).into_response()
}

// ─── Vector Store Endpoints ───

#[derive(Debug, Deserialize)]
struct VsAddRequest {
    id: String,
    content: String,
    embedding: Vec<f32>,
    metadata: Option<serde_json::Value>,
}

async fn vs_add_document(
    State(state): State<AppState>,
    headers: HeaderMap,
    ConnectInfo(addr): ConnectInfo<std::net::SocketAddr>,
    Json(req): Json<VsAddRequest>,
) -> Response {
    if let Some(err_resp) = check_auth_for_key_mgmt(
        &headers,
        &state,
        client_ip_from_req(&headers, &state, &addr),
    )
    .await
    .into_error_response()
    {
        return err_resp;
    }

    let vs = match &state.vector_store {
        Some(v) => v,
        None => {
            return (
                StatusCode::NOT_IMPLEMENTED,
                Json(serde_json::json!({"error": "Vector store not enabled"})),
            )
                .into_response()
        }
    };

    match vs
        .add_document(req.id, req.content, req.embedding, req.metadata)
        .await
    {
        Ok(doc) => Json(doc).into_response(),
        Err(e) => (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({"error": e})),
        )
            .into_response(),
    }
}

#[derive(Debug, Deserialize)]
struct VsAddBatchRequest {
    documents: Vec<VsAddRequest>,
}

async fn vs_add_batch(
    State(state): State<AppState>,
    headers: HeaderMap,
    ConnectInfo(addr): ConnectInfo<std::net::SocketAddr>,
    Json(req): Json<VsAddBatchRequest>,
) -> Response {
    if let Some(err_resp) = check_auth_for_key_mgmt(
        &headers,
        &state,
        client_ip_from_req(&headers, &state, &addr),
    )
    .await
    .into_error_response()
    {
        return err_resp;
    }

    let vs = match &state.vector_store {
        Some(v) => v,
        None => {
            return (
                StatusCode::NOT_IMPLEMENTED,
                Json(serde_json::json!({"error": "Vector store not enabled"})),
            )
                .into_response()
        }
    };

    let docs: Vec<(String, String, Vec<f32>, Option<serde_json::Value>)> = req
        .documents
        .into_iter()
        .map(|d| (d.id, d.content, d.embedding, d.metadata))
        .collect();

    match vs.add_documents(docs).await {
        Ok(added) => {
            Json(serde_json::json!({"added": added.len(), "documents": added})).into_response()
        }
        Err(e) => (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({"error": e})),
        )
            .into_response(),
    }
}

#[derive(Debug, Deserialize)]
struct VsSearchRequest {
    embedding: Vec<f32>,
    top_k: Option<usize>,
}

async fn vs_search(
    State(state): State<AppState>,
    headers: HeaderMap,
    ConnectInfo(addr): ConnectInfo<std::net::SocketAddr>,
    Json(req): Json<VsSearchRequest>,
) -> Response {
    if !check_auth_any(
        &headers,
        &state,
        client_ip_from_req(&headers, &state, &addr),
    )
    .await
    {
        return StatusCode::UNAUTHORIZED.into_response();
    }

    let vs = match &state.vector_store {
        Some(v) => v,
        None => {
            return (
                StatusCode::NOT_IMPLEMENTED,
                Json(serde_json::json!({"error": "Vector store not enabled"})),
            )
                .into_response()
        }
    };

    let top_k = req.top_k.unwrap_or(5);
    let results = vs.search(&req.embedding, top_k).await;
    Json(serde_json::json!({"results": results, "count": results.len()})).into_response()
}

async fn vs_list_documents(
    State(state): State<AppState>,
    headers: HeaderMap,
    ConnectInfo(addr): ConnectInfo<std::net::SocketAddr>,
) -> Response {
    if !check_auth_any(
        &headers,
        &state,
        client_ip_from_req(&headers, &state, &addr),
    )
    .await
    {
        return StatusCode::UNAUTHORIZED.into_response();
    }

    let vs = match &state.vector_store {
        Some(v) => v,
        None => {
            return (
                StatusCode::NOT_IMPLEMENTED,
                Json(serde_json::json!({"error": "Vector store not enabled"})),
            )
                .into_response()
        }
    };

    let docs = vs.list_documents().await;
    Json(serde_json::json!({"documents": docs, "count": docs.len()})).into_response()
}

async fn vs_get_document(
    State(state): State<AppState>,
    headers: HeaderMap,
    ConnectInfo(addr): ConnectInfo<std::net::SocketAddr>,
    Path(id): Path<String>,
) -> Response {
    if !check_auth_any(
        &headers,
        &state,
        client_ip_from_req(&headers, &state, &addr),
    )
    .await
    {
        return StatusCode::UNAUTHORIZED.into_response();
    }

    let vs = match &state.vector_store {
        Some(v) => v,
        None => return StatusCode::NOT_IMPLEMENTED.into_response(),
    };

    match vs.get_document(&id).await {
        Some(doc) => Json(doc).into_response(),
        None => (
            StatusCode::NOT_FOUND,
            Json(serde_json::json!({"error": "Document not found"})),
        )
            .into_response(),
    }
}

async fn vs_delete_document(
    State(state): State<AppState>,
    headers: HeaderMap,
    ConnectInfo(addr): ConnectInfo<std::net::SocketAddr>,
    Path(id): Path<String>,
) -> Response {
    if let Some(err_resp) = check_auth_for_key_mgmt(
        &headers,
        &state,
        client_ip_from_req(&headers, &state, &addr),
    )
    .await
    .into_error_response()
    {
        return err_resp;
    }

    let vs = match &state.vector_store {
        Some(v) => v,
        None => return StatusCode::NOT_IMPLEMENTED.into_response(),
    };

    if vs.delete_document(&id).await {
        Json(serde_json::json!({"status": "deleted", "id": id})).into_response()
    } else {
        api_error(
            StatusCode::NOT_FOUND,
            "invalid_request_error",
            "Document not found",
        )
    }
}

async fn vs_clear(
    State(state): State<AppState>,
    headers: HeaderMap,
    ConnectInfo(addr): ConnectInfo<std::net::SocketAddr>,
) -> Response {
    if let Some(err_resp) = check_auth_for_key_mgmt(
        &headers,
        &state,
        client_ip_from_req(&headers, &state, &addr),
    )
    .await
    .into_error_response()
    {
        return err_resp;
    }

    let vs = match &state.vector_store {
        Some(v) => v,
        None => return StatusCode::NOT_IMPLEMENTED.into_response(),
    };

    vs.clear().await;
    Json(serde_json::json!({"status": "cleared"})).into_response()
}

async fn vs_stats(
    State(state): State<AppState>,
    headers: HeaderMap,
    ConnectInfo(addr): ConnectInfo<std::net::SocketAddr>,
) -> Response {
    if !check_auth_any(
        &headers,
        &state,
        client_ip_from_req(&headers, &state, &addr),
    )
    .await
    {
        return StatusCode::UNAUTHORIZED.into_response();
    }

    let vs = match &state.vector_store {
        Some(v) => v,
        None => return StatusCode::NOT_IMPLEMENTED.into_response(),
    };

    let count = vs.len().await;
    Json(serde_json::json!({"document_count": count, "enabled": vs.is_enabled()})).into_response()
}

// ─── Semantic Cache Endpoints ───

#[tracing::instrument(skip_all, fields(endpoint = "/v1/cache/stats"))]
async fn cache_stats(
    State(state): State<AppState>,
    headers: HeaderMap,
    ConnectInfo(addr): ConnectInfo<std::net::SocketAddr>,
) -> Response {
    if let Some(err_resp) = check_auth_for_key_mgmt(
        &headers,
        &state,
        client_ip_from_req(&headers, &state, &addr),
    )
    .await
    .into_error_response()
    {
        return err_resp;
    }

    match &state.semantic_cache {
        Some(cache) => {
            let c = cache.lock().await;
            let stats = c.stats();
            Json(serde_json::json!({
                "enabled": true,
                "entries": stats.entries,
                "hits": stats.hits,
                "misses": stats.misses,
                "hit_rate": stats.hit_rate(),
                "tokens_saved": stats.tokens_saved,
                "evictions": stats.evictions,
            }))
            .into_response()
        }
        None => Json(serde_json::json!({
            "enabled": false,
            "entries": 0,
            "hits": 0,
            "misses": 0,
            "hit_rate": 0.0,
            "tokens_saved": 0,
            "evictions": 0,
        }))
        .into_response(),
    }
}

#[tracing::instrument(skip_all, fields(endpoint = "/v1/cache/clear"))]
async fn cache_clear(
    State(state): State<AppState>,
    headers: HeaderMap,
    ConnectInfo(addr): ConnectInfo<std::net::SocketAddr>,
) -> Response {
    if let Some(err_resp) = check_auth_for_key_mgmt(
        &headers,
        &state,
        client_ip_from_req(&headers, &state, &addr),
    )
    .await
    .into_error_response()
    {
        return err_resp;
    }

    match &state.semantic_cache {
        Some(cache) => {
            let mut c = cache.lock().await;
            c.clear();
            Json(serde_json::json!({"status": "cleared"})).into_response()
        }
        None => api_error(
            StatusCode::NOT_IMPLEMENTED,
            "invalid_request_error",
            "Semantic cache not enabled",
        ),
    }
}

/// Transparently restart a model backend when it entered a fatal runtime state
/// (e.g. Vulkan `ErrorDeviceLost`). Halves `ubatch_size` (down to 256) on retry
/// so the GPU command buffer stays below kernel lockup timeouts.
async fn maybe_recover_backend(
    state: &AppState,
    model_id: &str,
    backend: Arc<dyn Backend>,
) -> Arc<dyn Backend> {
    if !backend.needs_recovery() {
        return backend;
    }
    let stored_cfg = {
        let mgr = state.model_manager.lock().await;
        mgr.get_load_config(model_id)
    };
    let Some(mut cfg) = stored_cfg else {
        tracing::warn!(
            "Model '{}' needs recovery but has no stored load_config — keeping current backend",
            model_id
        );
        return backend;
    };

    if cfg.ubatch_size > 256 {
        cfg.ubatch_size = (cfg.ubatch_size / 2).max(256);
    }
    tracing::warn!(
        "Auto-recovering model '{}' after GPU/backend failure (ubatch_size={})...",
        model_id,
        cfg.ubatch_size
    );

    let Ok(hardware) = tokio::task::spawn_blocking(athenas_core::HardwareDetector::detect)
        .await
        .map_err(|_| ())
        .and_then(|r| r.map_err(|_| ()))
    else {
        return backend;
    };
    let Ok(mut fresh) = BackendFactory::create_for_model(
        athenas_core::BackendType::Auto,
        &hardware,
        &cfg.model_path,
    ) else {
        return backend;
    };

    let cfg_clone = cfg.clone();
    if let Err(e) = fresh.load_model(cfg).await {
        tracing::error!("Auto-recovery of '{}' failed: {}", model_id, e);
        return backend;
    }

    let mut mgr = state.model_manager.lock().await;
    mgr.replace_backend(model_id, fresh, cfg_clone);
    mgr.get(Some(model_id)).unwrap_or(backend)
}

/// Apply per-model effective profile defaults to any omitted request fields.
fn apply_model_profile_to_chat_request(
    req: &mut ChatRequest,
    eff: &athenas_core::EffectiveModelProfile,
) {
    if req.temperature.is_none() {
        req.temperature = Some(eff.temperature);
    }
    if req.top_p.is_none() {
        req.top_p = Some(eff.top_p);
    }
    if req.min_p.is_none() {
        req.min_p = eff.min_p;
    }
    if req.top_k.is_none() {
        req.top_k = eff.top_k;
    }
    if req.repeat_penalty.is_none() {
        req.repeat_penalty = eff.repeat_penalty;
    }
    if req.presence_penalty.is_none() {
        req.presence_penalty = eff.presence_penalty;
    }
    if req.frequency_penalty.is_none() {
        req.frequency_penalty = eff.frequency_penalty;
    }
    if req.max_tokens.is_none() {
        req.max_tokens = Some(eff.max_tokens);
    }
    if req.reasoning_effort.is_none() {
        if !eff.reasoning_enabled || eff.reasoning_budget == 0 {
            req.reasoning_effort = Some("none".to_string());
        } else {
            req.reasoning_effort = Some("on".to_string());
        }
    }
    if let Some(ref sys) = eff.system_prompt {
        if !sys.trim().is_empty()
            && !req
                .messages
                .iter()
                .any(|m| matches!(m.role, athenas_inference::Role::System))
        {
            req.messages.insert(0, ChatMessage::system(sys.clone()));
        }
    }
}

#[tracing::instrument(skip_all, fields(endpoint = "GET /v1/models/:id/profile"))]
async fn get_model_profile_endpoint(
    State(state): State<AppState>,
    headers: HeaderMap,
    ConnectInfo(addr): ConnectInfo<std::net::SocketAddr>,
    axum::extract::Path(id): axum::extract::Path<String>,
) -> Response {
    let client_ip = client_ip_from_req(&headers, &state, &addr);
    if !check_auth_any(&headers, &state, client_ip).await {
        return api_error(
            StatusCode::UNAUTHORIZED,
            "authentication_error",
            "Invalid or missing API key",
        );
    }
    let resolved_id = {
        let mgr = state.model_manager.lock().await;
        mgr.resolve_id(&id).unwrap_or_else(|| id.clone())
    };
    let profile = {
        let mgr = state.model_manager.lock().await;
        mgr.get_profile(&resolved_id)
    };
    let effective = profile.resolve(&state.inference_defaults);
    Json(serde_json::json!({
        "model_id": resolved_id,
        "profile": profile,
        "effective": effective,
    }))
    .into_response()
}

#[tracing::instrument(skip_all, fields(endpoint = "PUT /v1/models/:id/profile"))]
async fn update_model_profile_endpoint(
    State(state): State<AppState>,
    headers: HeaderMap,
    ConnectInfo(addr): ConnectInfo<std::net::SocketAddr>,
    axum::extract::Path(id): axum::extract::Path<String>,
    Json(patch): Json<athenas_core::ModelProfile>,
) -> Response {
    let client_ip = client_ip_from_req(&headers, &state, &addr);
    match check_auth_for_key_mgmt(&headers, &state, client_ip).await {
        AdminAuthResult::Allowed => {}
        AdminAuthResult::Unauthorized => {
            return api_error(
                StatusCode::UNAUTHORIZED,
                "authentication_error",
                "Invalid or missing API key",
            );
        }
        AdminAuthResult::Forbidden => {
            return api_error(
                StatusCode::FORBIDDEN,
                "permission_error",
                "Admin privileges required to update model profiles",
            );
        }
    }

    let reload_required = patch.context_size.is_some()
        || patch.batch_size.is_some()
        || patch.ubatch_size.is_some()
        || patch.gpu_layers.is_some()
        || patch.flash_attention.is_some()
        || patch.kv_cache_type.is_some()
        || patch.parallel_slots.is_some()
        || patch.reasoning_budget.is_some()
        || patch.draft_model.is_some()
        || patch.draft_max_tokens.is_some()
        || patch.spec_mode.is_some()
        || patch.prompt_cache_enabled.is_some()
        || patch.load_mode.is_some()
        || patch.lazy_mode.is_some()
        || patch.moe_offload.is_some()
        || patch.moe_cpu_layers.is_some()
        || patch.moe_cache_mib.is_some()
        || patch.moe_cache_cpu_share.is_some();

    let resolved_id = {
        let mgr = state.model_manager.lock().await;
        mgr.resolve_id(&id).unwrap_or_else(|| id.clone())
    };

    let mut profile = {
        let mgr = state.model_manager.lock().await;
        mgr.get_profile(&resolved_id)
    };
    profile.merge_patch(patch);

    let id_for_save = resolved_id.clone();
    let prof_for_save = profile.clone();
    let save_res = tokio::task::spawn_blocking(move || {
        athenas_core::ModelProfileStore::default_store().save(&id_for_save, &prof_for_save)
    })
    .await;
    if let Ok(Err(e)) = save_res {
        return api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            format!("Failed to persist model profile: {e}"),
        );
    }

    {
        let mut mgr = state.model_manager.lock().await;
        mgr.set_profile(&resolved_id, profile.clone());
    }

    let effective = profile.resolve(&state.inference_defaults);
    Json(serde_json::json!({
        "model_id": resolved_id,
        "profile": profile,
        "effective": effective,
        "reload_required": reload_required,
    }))
    .into_response()
}

#[tracing::instrument(skip_all, fields(endpoint = "DELETE /v1/models/:id/profile"))]
async fn delete_model_profile_endpoint(
    State(state): State<AppState>,
    headers: HeaderMap,
    ConnectInfo(addr): ConnectInfo<std::net::SocketAddr>,
    axum::extract::Path(id): axum::extract::Path<String>,
) -> Response {
    let client_ip = client_ip_from_req(&headers, &state, &addr);
    match check_auth_for_key_mgmt(&headers, &state, client_ip).await {
        AdminAuthResult::Allowed => {}
        AdminAuthResult::Unauthorized => {
            return api_error(
                StatusCode::UNAUTHORIZED,
                "authentication_error",
                "Invalid or missing API key",
            );
        }
        AdminAuthResult::Forbidden => {
            return api_error(
                StatusCode::FORBIDDEN,
                "permission_error",
                "Admin privileges required to delete model profiles",
            );
        }
    }

    let resolved_id = {
        let mgr = state.model_manager.lock().await;
        mgr.resolve_id(&id).unwrap_or_else(|| id.clone())
    };
    let id_for_del = resolved_id.clone();
    let _ = tokio::task::spawn_blocking(move || {
        athenas_core::ModelProfileStore::default_store().delete(&id_for_del)
    })
    .await;
    {
        let mut mgr = state.model_manager.lock().await;
        mgr.set_profile(&resolved_id, athenas_core::ModelProfile::default());
    }
    Json(serde_json::json!({
        "status": "reset",
        "model_id": resolved_id,
    }))
    .into_response()
}

/// Build an OpenAI-compatible SSE `delta` object from a backend `StreamChunk`.
/// Reasoning tokens go to `delta.reasoning_content` (never `delta.content`) so
/// clients such as OpenCode can separate thinking traces from the final answer.
fn build_chat_stream_delta(
    chunk: &StreamChunk,
    first_chunk: &mut bool,
) -> Option<serde_json::Value> {
    let mut delta = serde_json::Map::new();
    if chunk.is_reasoning {
        if chunk.text.is_empty() {
            return None;
        }
        if *first_chunk {
            *first_chunk = false;
            delta.insert("role".to_string(), serde_json::json!("assistant"));
        }
        delta.insert(
            "reasoning_content".to_string(),
            serde_json::json!(chunk.text),
        );
        return Some(serde_json::Value::Object(delta));
    }

    let has_text = !chunk.text.is_empty();
    let has_tool_calls = chunk.tool_calls_delta.is_some();
    if !has_text && !has_tool_calls {
        return None;
    }

    if *first_chunk {
        *first_chunk = false;
        delta.insert("role".to_string(), serde_json::json!("assistant"));
    }
    if has_text {
        delta.insert("content".to_string(), serde_json::json!(chunk.text));
    }
    if let Some(ref tc) = chunk.tool_calls_delta {
        delta.insert("tool_calls".to_string(), tc.clone());
    }
    Some(serde_json::Value::Object(delta))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::sync::Mutex;

    #[test]
    fn mask_api_key_standard() {
        assert_eq!(mask_api_key("sk-ath-abcdef1234567890"), "sk-ath-…7890");
    }

    #[test]
    fn public_model_name_strips_gguf_path() {
        let path = "/root/.athenas/models/foo/athenas-guard-9b-clef-Q4_K_M.gguf";
        assert_eq!(
            public_model_name(path, "", None::<String>),
            "athenas-guard-9b-clef-Q4_K_M"
        );
    }

    #[test]
    fn public_model_name_prefers_request_id() {
        assert_eq!(
            public_model_name("athenas-guard-9b-clef-Q4_K_M", "other", None::<String>),
            "athenas-guard-9b-clef-Q4_K_M"
        );
    }

    #[test]
    fn systemone_response_replaces_model_path() {
        let mut resp = serde_json::json!({
            "model": "/root/.athenas/models/athenas-guard-9b-clef-Q4_K_M.gguf",
            "choices": []
        });
        set_json_model_field(&mut resp, "athenas-guard-9b-clef-Q4_K_M");
        assert_eq!(
            resp.get("model").and_then(|v| v.as_str()),
            Some("athenas-guard-9b-clef-Q4_K_M")
        );
    }

    #[test]
    fn mask_api_key_no_prefix() {
        assert_eq!(mask_api_key("someotherkey"), "…rkey");
    }

    #[test]
    fn mask_api_key_short() {
        assert_eq!(mask_api_key("abc"), "…abc");
    }

    #[test]
    fn client_ip_no_proxy() {
        let state_addr: std::net::SocketAddr = "1.2.3.4:5678".parse().unwrap();
        let mut headers = HeaderMap::new();
        headers.insert(
            "x-forwarded-for",
            axum::http::HeaderValue::from_static("9.9.9.9"),
        );
        // trust_proxy_headers = false → socket IP wins, XFF ignored
        let state = test_app_state();
        let ip = client_ip_from_req(&headers, &state, &state_addr);
        assert_eq!(ip, Some("1.2.3.4".parse().unwrap()));
    }

    #[test]
    fn client_ip_with_proxy() {
        let state_addr: std::net::SocketAddr = "10.0.0.1:5678".parse().unwrap();
        let mut headers = HeaderMap::new();
        headers.insert(
            "x-forwarded-for",
            axum::http::HeaderValue::from_static("9.9.9.9, 8.8.8.8"),
        );
        let mut state = test_app_state();
        state.trust_proxy_headers = true;
        let ip = client_ip_from_req(&headers, &state, &state_addr);
        // First XFF entry wins
        assert_eq!(ip, Some("9.9.9.9".parse().unwrap()));
    }

    #[test]
    fn sanitize_upload_filename_prevents_traversal() {
        assert_eq!(
            sanitize_upload_filename(Some("clip.wav"), "audio.wav"),
            "clip.wav"
        );
        assert_eq!(
            sanitize_upload_filename(Some("../../etc/passwd"), "audio.wav"),
            "passwd"
        );
        assert_eq!(
            sanitize_upload_filename(Some("..\\..\\secret.wav"), "audio.wav"),
            "secret.wav"
        );
        assert_eq!(
            sanitize_upload_filename(Some(".."), "audio.wav"),
            "audio.wav"
        );
        assert_eq!(
            sanitize_upload_filename(Some("foo..bar.wav"), "audio.wav"),
            "audio.wav"
        );
        assert_eq!(sanitize_upload_filename(Some(""), "audio.wav"), "audio.wav");
        assert_eq!(sanitize_upload_filename(None, "audio.wav"), "audio.wav");
    }

    #[test]
    fn checkpoint_name_validation() {
        assert!(is_valid_checkpoint_name("ckpt_1"));
        assert!(is_valid_checkpoint_name("my-checkpoint.bin"));
        assert!(!is_valid_checkpoint_name(""));
        assert!(!is_valid_checkpoint_name(".."));
        assert!(!is_valid_checkpoint_name("../evil"));
        assert!(!is_valid_checkpoint_name("a/b"));
        assert!(!is_valid_checkpoint_name("a\\b"));
    }

    #[test]
    fn chat_completion_message_preserves_tool_fields() {
        let json = r#"{
            "role": "assistant",
            "content": null,
            "name": "helper",
            "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}],
            "tool_call_id": "call_1"
        }"#;
        let msg: ChatCompletionMessage = serde_json::from_str(json).unwrap();
        assert_eq!(msg.role, "assistant");
        assert_eq!(msg.name.as_deref(), Some("helper"));
        assert!(msg.tool_calls.is_some());
        assert_eq!(msg.tool_call_id.as_deref(), Some("call_1"));
    }

    #[tokio::test]
    async fn admin_auth_separates_tenant_and_admin_keys() {
        let dir = std::env::temp_dir().join(format!("athenas-admin-test-{}", uuid::Uuid::new_v4()));
        let mut mgr = crate::api_keys::ApiKeyManager::new(dir);
        let tenant = mgr.create_key("tenant", 60, 0, vec![], None);
        let admin = mgr.create_key_with_admin("admin", 60, 0, vec![], None, true);

        let mut state = test_app_state();
        state.api_key_manager = Some(Arc::new(Mutex::new(mgr)));

        let remote_ip: Option<std::net::IpAddr> = Some("8.8.8.8".parse().unwrap());
        let loopback_ip: Option<std::net::IpAddr> = Some("127.0.0.1".parse().unwrap());

        // Loopback is always admin
        assert!(matches!(
            check_auth_for_key_mgmt(&HeaderMap::new(), &state, loopback_ip).await,
            AdminAuthResult::Allowed
        ));

        // Remote without token -> Unauthorized
        assert!(matches!(
            check_auth_for_key_mgmt(&HeaderMap::new(), &state, remote_ip).await,
            AdminAuthResult::Unauthorized
        ));

        // Remote with tenant key -> Forbidden
        let mut tenant_headers = HeaderMap::new();
        tenant_headers.insert(
            "authorization",
            format!("Bearer {}", tenant.api_key).parse().unwrap(),
        );
        assert!(matches!(
            check_auth_for_key_mgmt(&tenant_headers, &state, remote_ip).await,
            AdminAuthResult::Forbidden
        ));

        // Remote with admin key -> Allowed
        let mut admin_headers = HeaderMap::new();
        admin_headers.insert(
            "authorization",
            format!("Bearer {}", admin.api_key).parse().unwrap(),
        );
        assert!(matches!(
            check_auth_for_key_mgmt(&admin_headers, &state, remote_ip).await,
            AdminAuthResult::Allowed
        ));
    }

    #[test]
    fn build_chat_stream_delta_separates_reasoning_content_and_tool_calls() {
        let mut first = true;

        // First chunk is reasoning -> emits role + reasoning_content, never content
        let reasoning_chunk = StreamChunk {
            text: "Let me think...".to_string(),
            is_reasoning: true,
            ..Default::default()
        };
        let d1 = build_chat_stream_delta(&reasoning_chunk, &mut first).unwrap();
        assert_eq!(d1["role"], "assistant");
        assert_eq!(d1["reasoning_content"], "Let me think...");
        assert!(d1.get("content").is_none());
        assert!(!first);

        // Next chunk is normal answer content -> emits content only
        let content_chunk = StreamChunk {
            text: "Hello!".to_string(),
            is_reasoning: false,
            ..Default::default()
        };
        let d2 = build_chat_stream_delta(&content_chunk, &mut first).unwrap();
        assert!(d2.get("role").is_none());
        assert!(d2.get("reasoning_content").is_none());
        assert_eq!(d2["content"], "Hello!");

        // Tool calls delta -> emits tool_calls without bogus empty content
        let tc_chunk = StreamChunk {
            tool_calls_delta: Some(serde_json::json!([{"index": 0, "id": "call_1"}])),
            ..Default::default()
        };
        let d3 = build_chat_stream_delta(&tc_chunk, &mut first).unwrap();
        assert!(d3.get("content").is_none());
        assert!(d3["tool_calls"].is_array());

        // Empty chunk -> skipped
        assert!(build_chat_stream_delta(&StreamChunk::default(), &mut first).is_none());
    }

    #[test]
    fn apply_model_profile_fills_omitted_fields_without_overriding_client() {
        let global = athenas_core::AppConfig::default().inference;
        let profile = athenas_core::ModelProfile {
            temperature: Some(0.25),
            min_p: Some(0.05),
            repeat_penalty: Some(1.08),
            max_tokens: Some(4096),
            system_prompt: Some("You are a coding assistant.".to_string()),
            ..Default::default()
        };
        let eff = profile.resolve(&global);

        let mut req = ChatRequest {
            messages: vec![ChatMessage::user("hi")],
            temperature: Some(0.9), // explicit client value must win
            ..Default::default()
        };
        apply_model_profile_to_chat_request(&mut req, &eff);
        assert_eq!(req.temperature, Some(0.9));
        assert_eq!(req.min_p, Some(0.05));
        assert_eq!(req.repeat_penalty, Some(1.08));
        assert_eq!(req.max_tokens, Some(4096));
        assert_eq!(req.messages.len(), 2);
        assert!(matches!(
            req.messages[0].role,
            athenas_inference::Role::System
        ));
    }

    fn test_app_state() -> AppState {
        AppState {
            model_manager: Arc::new(Mutex::new(crate::model_manager::ModelManager::new())),
            session_manager: Arc::new(
                Mutex::new(crate::session_manager::SessionManager::default()),
            ),
            slot_manager: None,
            api_key_manager: None,
            model_router: None,
            audit_logger: None,
            vector_store: None,
            semantic_cache: None,
            metrics: Arc::new(crate::metrics::Metrics::new()),
            semaphore: Arc::new(Semaphore::new(10)),
            start_time: std::time::Instant::now(),
            waiting_requests: Arc::new(std::sync::atomic::AtomicU32::new(0)),
            active_requests: Arc::new(std::sync::atomic::AtomicU32::new(0)),
            queue_visibility: false,
            auto_install_deps: false,
            trust_proxy_headers: false,
            max_loaded_models: 0,
            load_ram_check: true,
            inference_defaults: athenas_core::AppConfig::default().inference,
        }
    }
}

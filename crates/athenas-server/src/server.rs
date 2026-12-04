use std::sync::Arc;
use std::time::Duration;

use tokio::sync::{Mutex, Semaphore};
use tracing::info;

use athenas_core::{AppConfig, ModelProfile, Result};
use athenas_inference::{Backend, ModelLoadConfig};

use crate::api_keys::{ApiKeyManager, SharedApiKeyManager};
use crate::audit_log::{AuditLogger, SharedAuditLogger};
use crate::metrics::{Metrics, SharedMetrics};
use crate::middleware::{RateLimiter, SharedRateLimiter};
use crate::model_manager::{ModelManager, SharedModelManager};
use crate::model_router::{ModelRouter, SharedModelRouter};
use crate::semantic_cache::{SemanticCache, SharedSemanticCache};
use crate::session_manager::{SessionManager, SharedSessionManager};
use crate::slot_manager::SlotManager;
use crate::vector_store::{SharedVectorStore, VectorStore, VectorStoreConfig};

pub struct ApiServer {
    config: AppConfig,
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
}

impl ApiServer {
    pub fn new(config: AppConfig, backend: Box<dyn Backend>) -> Self {
        let model_manager = Arc::new(Mutex::new(ModelManager::with_default(backend)));
        Self::with_model_manager(config, model_manager)
    }

    pub fn new_with_load_config(
        config: AppConfig,
        backend: Box<dyn Backend>,
        load_config: ModelLoadConfig,
        profile: ModelProfile,
    ) -> Self {
        let mut mgr = ModelManager::new();
        mgr.add_with_config(backend, Some(load_config), profile);
        Self::with_model_manager(config, Arc::new(Mutex::new(mgr)))
    }

    fn with_model_manager(config: AppConfig, model_manager: SharedModelManager) -> Self {
        let metrics = Arc::new(Metrics::new());
        let semaphore = Arc::new(Semaphore::new(
            config.server.max_concurrent_requests as usize,
        ));
        let rate_limiter = Arc::new(RateLimiter::new(
            config.server.rate_limit_per_second,
            config.server.rate_limit_per_second,
            config.server.trust_proxy_headers,
        ));
        let session_manager = Arc::new(Mutex::new(SessionManager::new(100, 4)));

        Self {
            config,
            model_manager,
            metrics,
            semaphore,
            rate_limiter,
            session_manager,
            slot_manager: None,
            api_key_manager: None,
            model_router: None,
            audit_logger: None,
            vector_store: None,
            semantic_cache: None,
        }
    }

    /// Create an ApiServer with an existing shared model manager.
    pub fn with_manager(config: AppConfig, manager: SharedModelManager) -> Self {
        let metrics = Arc::new(Metrics::new());
        let semaphore = Arc::new(Semaphore::new(
            config.server.max_concurrent_requests as usize,
        ));
        let rate_limiter = Arc::new(RateLimiter::new(
            config.server.rate_limit_per_second,
            config.server.rate_limit_per_second,
            config.server.trust_proxy_headers,
        ));

        let session_manager = Arc::new(Mutex::new(SessionManager::new(100, 4)));

        Self {
            config,
            model_manager: manager,
            metrics,
            semaphore,
            rate_limiter,
            session_manager,
            slot_manager: None,
            api_key_manager: None,
            model_router: None,
            audit_logger: None,
            vector_store: None,
            semantic_cache: None,
        }
    }

    /// Attach a slot manager (for KV cache persistence with llama-server).
    pub fn with_slot_manager(mut self, slot_mgr: SlotManager) -> Self {
        self.slot_manager = Some(Arc::new(slot_mgr));
        self
    }

    /// Enable multi-tenant API key management.
    pub fn with_api_key_manager(mut self, mgr: ApiKeyManager) -> Self {
        self.api_key_manager = Some(Arc::new(Mutex::new(mgr)));
        self
    }

    /// Enable model routing with fallback chains.
    pub fn with_model_router(mut self, router: ModelRouter) -> Self {
        self.model_router = Some(Arc::new(Mutex::new(router)));
        self
    }

    /// Enable audit logging.
    pub fn with_audit_logger(mut self, logger: AuditLogger) -> Self {
        self.audit_logger = Some(Arc::new(Mutex::new(logger)));
        self
    }

    /// Enable the integrated vector store.
    pub fn with_vector_store(mut self, vs_config: VectorStoreConfig) -> Self {
        self.vector_store = Some(Arc::new(VectorStore::new(vs_config)));
        self
    }

    /// Enable the semantic cache.
    pub fn with_semantic_cache(mut self, cache: SemanticCache) -> Self {
        self.semantic_cache = Some(Arc::new(Mutex::new(cache)));
        self
    }

    /// Get the shared model manager (for loading/unloading models at runtime).
    pub fn model_manager(&self) -> SharedModelManager {
        self.model_manager.clone()
    }

    /// Get the shared session manager.
    pub fn session_manager(&self) -> SharedSessionManager {
        self.session_manager.clone()
    }

    /// Get the slot manager (if any).
    pub fn slot_manager(&self) -> Option<Arc<SlotManager>> {
        self.slot_manager.clone()
    }

    pub async fn start(&self, host: &str, port: u16) -> Result<()> {
        // Warn loudly when exposing the API without any authentication:
        // non-loopback bind + zero API keys = every route is open.
        let bind_ip: Option<std::net::IpAddr> = host.parse().ok();
        let is_loopback = bind_ip.map(|ip| ip.is_loopback()).unwrap_or(false);
        let is_wildcard = bind_ip.map(|ip| ip.is_unspecified()).unwrap_or(false);
        if !is_loopback || is_wildcard {
            let key_count = match &self.api_key_manager {
                Some(mgr) => mgr.lock().await.len(),
                None => 0,
            };
            if key_count == 0 {
                tracing::warn!(
                    "⚠️  Server binding to '{}' with NO API keys configured — \
                     the API is OPEN to anyone who can reach this address. \
                     Create a key with POST /v1/keys (from localhost) or via \
                     the TUI API Keys section.",
                    host
                );
            }
        }

        let app = crate::routes::create_router(
            self.model_manager.clone(),
            self.metrics.clone(),
            self.semaphore.clone(),
            self.rate_limiter.clone(),
            self.session_manager.clone(),
            self.slot_manager.clone(),
            self.api_key_manager.clone(),
            self.model_router.clone(),
            self.audit_logger.clone(),
            self.vector_store.clone(),
            self.semantic_cache.clone(),
            &self.config.server,
            &self.config.inference,
            self.config.inference.auto_install_deps,
        );

        let addr = format!("{}:{}", host, port);
        info!("Starting API server on http://{}", addr);

        let listener = tokio::net::TcpListener::bind(&addr)
            .await
            .map_err(|e| athenas_core::AthenasError::Server(format!("Failed to bind: {}", e)))?;

        axum::serve(
            listener,
            app.into_make_service_with_connect_info::<std::net::SocketAddr>(),
        )
        .with_graceful_shutdown(shutdown_signal())
        .await
        .map_err(|e| athenas_core::AthenasError::Server(format!("Server error: {}", e)))?;

        Ok(())
    }
}

async fn shutdown_signal() {
    let ctrl_c = async {
        if let Err(e) = tokio::signal::ctrl_c().await {
            tracing::error!("Failed to install Ctrl+C handler: {}", e);
        }
    };

    #[cfg(unix)]
    let terminate = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut signal) => {
                signal.recv().await;
            }
            Err(e) => {
                tracing::error!("Failed to install SIGTERM handler: {}", e);
                std::future::pending::<()>().await;
            }
        }
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {
            info!("Received Ctrl+C, shutting down server gracefully...");
        }
        _ = terminate => {
            info!("Received SIGTERM, shutting down server gracefully...");
        }
    }
}

#[allow(dead_code)]
fn _unused_timeout(secs: u64) -> Duration {
    Duration::from_secs(secs)
}

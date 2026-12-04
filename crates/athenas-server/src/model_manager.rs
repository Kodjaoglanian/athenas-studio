use std::collections::HashMap;
use std::sync::Arc;

use athenas_core::{ModelProfile, ModelProfileStore};
use athenas_inference::{Backend, ModelInfo, ModelLoadConfig};
use tokio::sync::Mutex;

/// Shared backend reference that can outlive the manager lock.
pub type SharedBackend = Arc<dyn Backend>;

/// Information about a loaded model entry in the manager.
#[derive(Debug, Clone)]
pub struct LoadedModel {
    pub id: String,
    pub model_info: ModelInfo,
    pub backend_name: String,
}

/// Manages multiple loaded model backends, keyed by model name.
/// Supports loading, unloading, and routing requests to the correct backend.
pub struct ModelManager {
    /// Map of model_id -> backend
    backends: HashMap<String, SharedBackend>,
    /// Per-model configuration overrides (hot-editable for generation params)
    profiles: HashMap<String, ModelProfile>,
    /// Last load configuration per model (used for transparent auto-recovery)
    load_configs: HashMap<String, ModelLoadConfig>,
    /// The default model id used when no model is specified in a request
    default_model: Option<String>,
}

impl Default for ModelManager {
    fn default() -> Self {
        Self::new()
    }
}

impl ModelManager {
    pub fn new() -> Self {
        Self {
            backends: HashMap::new(),
            profiles: HashMap::new(),
            load_configs: HashMap::new(),
            default_model: None,
        }
    }

    /// Create a manager pre-loaded with a single backend (backward compat).
    pub fn with_default(backend: Box<dyn Backend>) -> Self {
        let mut mgr = Self::new();
        mgr.add(backend);
        mgr
    }

    /// Add a backend to the manager. If it's the first, it becomes the default.
    pub fn add(&mut self, backend: Box<dyn Backend>) -> String {
        let id_hint = backend
            .model_info()
            .map(|i| i.name)
            .unwrap_or_else(|| "unknown".to_string());
        let profile = ModelProfileStore::default_store().load(&id_hint);
        self.add_with_config(backend, None, profile)
    }

    /// Add a backend along with its `ModelLoadConfig` and per-model `ModelProfile`.
    pub fn add_with_config(
        &mut self,
        backend: Box<dyn Backend>,
        load_config: Option<ModelLoadConfig>,
        profile: ModelProfile,
    ) -> String {
        let info = backend.model_info().unwrap_or(ModelInfo {
            name: "unknown".to_string(),
            context_size: 0,
            gpu_layers: 0,
            backend_name: backend.name().to_string(),
            draft_model: None,
        });
        let id = info.name.clone();
        self.backends.insert(id.clone(), Arc::from(backend));
        self.profiles.insert(id.clone(), profile);
        if let Some(cfg) = load_config {
            self.load_configs.insert(id.clone(), cfg);
        }
        if self.default_model.is_none() {
            self.default_model = Some(id.clone());
        }
        id
    }

    /// Replace an existing model's backend (e.g. after GPU `ErrorDeviceLost` recovery).
    pub fn replace_backend(
        &mut self,
        model_id: &str,
        backend: Box<dyn Backend>,
        load_config: ModelLoadConfig,
    ) {
        self.backends
            .insert(model_id.to_string(), Arc::from(backend));
        self.load_configs.insert(model_id.to_string(), load_config);
    }

    /// Get the in-memory `ModelProfile` for a model (falling back to disk/default).
    pub fn get_profile(&self, model_id: &str) -> ModelProfile {
        self.profiles
            .get(model_id)
            .cloned()
            .unwrap_or_else(|| ModelProfileStore::default_store().load(model_id))
    }

    /// Hot-update the in-memory `ModelProfile` for a loaded model.
    pub fn set_profile(&mut self, model_id: &str, profile: ModelProfile) {
        self.profiles.insert(model_id.to_string(), profile);
    }

    /// Retrieve the stored `ModelLoadConfig` for auto-recovery.
    pub fn get_load_config(&self, model_id: &str) -> Option<ModelLoadConfig> {
        self.load_configs.get(model_id).cloned()
    }

    /// Remove a model from the manager.
    ///
    /// The backend is immediately detached from the manager so no new requests
    /// are routed to it. If in-flight inference requests still hold `Arc`
    /// references, the backend's resources are released when the last reference
    /// is dropped (graceful drain via the backend's `Drop` impl).
    pub async fn remove(&mut self, model_id: &str) -> Result<(), String> {
        if self.backends.remove(model_id).is_some() {
            self.profiles.remove(model_id);
            self.load_configs.remove(model_id);
            tracing::info!("Model '{}' removed from manager", model_id);
            if self.default_model.as_deref() == Some(model_id) {
                self.default_model = self.backends.keys().next().cloned();
            }
            Ok(())
        } else {
            Err(format!("Model '{}' not found", model_id))
        }
    }

    /// Get an `Arc` reference to a backend by model id, or the default.
    /// The caller can release the manager lock and keep using the returned
    /// `Arc` for inference without blocking other requests.
    pub fn get(&self, model_id: Option<&str>) -> Option<SharedBackend> {
        match model_id {
            Some(id) if !id.is_empty() => self.backends.get(id).cloned(),
            _ => self
                .default_model
                .as_ref()
                .and_then(|id| self.backends.get(id).cloned()),
        }
    }

    /// Map a client-supplied model string to a loaded model id (exact, then
    /// case-insensitive, then `d1-2b` → `d1-2B-Q4_K_M` style prefix match).
    /// Empty `requested` falls back to the default model id.
    pub fn resolve_id(&self, requested: &str) -> Option<String> {
        if requested.is_empty() {
            return self.default_model.clone();
        }
        if self.backends.contains_key(requested) {
            return Some(requested.to_string());
        }
        Self::match_model_id(self.backends.keys().map(|s| s.as_str()), requested)
    }

    /// Backend for a resolved id, or the default when `requested` is empty.
    pub fn get_resolved(&self, requested: &str) -> Option<SharedBackend> {
        if requested.is_empty() {
            return self.get(None);
        }
        self.resolve_id(requested)
            .and_then(|id| self.backends.get(&id).cloned())
    }

    fn normalize_model_key(s: &str) -> String {
        s.to_ascii_lowercase().replace(['_', ' '], "-")
    }

    fn match_model_id<'a>(
        loaded_ids: impl Iterator<Item = &'a str>,
        requested: &str,
    ) -> Option<String> {
        let want = Self::normalize_model_key(requested);
        let mut prefix_hit: Option<String> = None;
        for id in loaded_ids {
            let normalized = Self::normalize_model_key(id);
            if normalized == want || id.eq_ignore_ascii_case(requested) {
                return Some(id.to_string());
            }
            if normalized.starts_with(&format!("{want}-")) && prefix_hit.is_none() {
                prefix_hit = Some(id.to_string());
            }
        }
        prefix_hit
    }

    /// Get the default model id.
    pub fn default_id(&self) -> Option<&str> {
        self.default_model.as_deref()
    }

    /// Set the default model.
    pub fn set_default(&mut self, model_id: &str) -> Result<(), String> {
        if self.backends.contains_key(model_id) {
            self.default_model = Some(model_id.to_string());
            Ok(())
        } else {
            Err(format!("Model '{}' not found", model_id))
        }
    }

    /// List all loaded models.
    pub fn list(&self) -> Vec<LoadedModel> {
        self.backends
            .iter()
            .map(|(id, backend)| {
                let info = backend.model_info().unwrap_or(ModelInfo {
                    name: id.clone(),
                    context_size: 0,
                    gpu_layers: 0,
                    backend_name: backend.name().to_string(),
                    draft_model: None,
                });
                LoadedModel {
                    id: id.clone(),
                    model_info: info,
                    backend_name: backend.name().to_string(),
                }
            })
            .collect()
    }

    /// Check if any model is loaded.
    pub fn has_models(&self) -> bool {
        !self.backends.is_empty()
    }

    /// Get the number of loaded models.
    pub fn count(&self) -> usize {
        self.backends.len()
    }
}

/// Shared, thread-safe wrapper around ModelManager.
pub type SharedModelManager = Arc<Mutex<ModelManager>>;

#[cfg(test)]
mod tests {
    use super::ModelManager;

    #[test]
    fn match_model_id_alias_prefix() {
        let ids = ["LFM3-Omni-2B-Q4_K_M", "d1-2B-Q4_K_M"];
        assert_eq!(
            ModelManager::match_model_id(ids.into_iter(), "d1-2b").as_deref(),
            Some("d1-2B-Q4_K_M")
        );
        assert_eq!(
            ModelManager::match_model_id(ids.into_iter(), "d1-2B-Q4_K_M").as_deref(),
            Some("d1-2B-Q4_K_M")
        );
        assert!(ModelManager::match_model_id(ids.into_iter(), "nope").is_none());
    }
}

//! Per-model cache of LoRA listings discovered from the backend.
//!
//! LoRA discovery is cheap when the model is already resident, but llama-swap
//! routes `GET /sdapi/v1/loras` like an inference request — a cold model gets
//! loaded to answer it. A short TTL keeps repeated `list_loras` calls free
//! while still picking up LoRA files dropped into the LoRA directory, and a
//! `refresh` argument lets a client bypass the cache explicitly.
//!
//! The cache is `Arc`-shared through [`crate::tools::ToolContext`], so every
//! MCP session shares one listing per model.

use std::{
    collections::HashMap,
    sync::{Mutex, PoisonError},
    time::{Duration, Instant},
};

use crate::client::LoraInfo;

/// Default freshness window for a cached listing.
pub const DEFAULT_TTL_SECS: u64 = 60;

#[derive(Debug, Clone)]
struct Entry {
    fetched: Instant,
    loras: Vec<LoraInfo>,
}

/// TTL-bounded cache of LoRA listings keyed by canonical model name.
#[derive(Debug)]
pub struct LoraCache {
    ttl: Duration,
    entries: Mutex<HashMap<String, Entry>>,
}

impl LoraCache {
    /// A cache with the given freshness window. A zero duration disables
    /// caching entirely: every lookup misses and every fetch stores nothing.
    pub fn new(ttl: Duration) -> Self {
        Self {
            ttl,
            entries: Mutex::new(HashMap::new()),
        }
    }

    /// The freshness window.
    pub fn ttl(&self) -> Duration {
        self.ttl
    }

    /// True when entries are retained at all.
    pub fn enabled(&self) -> bool {
        !self.ttl.is_zero()
    }

    /// The cached listing for `model`, if present and unexpired.
    pub fn get(&self, model: &str) -> Option<Vec<LoraInfo>> {
        if !self.enabled() {
            return None;
        }
        let entries = self.entries.lock().ok()?;
        let entry = entries.get(model)?;
        if entry.fetched.elapsed() > self.ttl {
            return None;
        }
        Some(entry.loras.clone())
    }

    /// Record a freshly fetched listing for `model`.
    pub fn put(&self, model: &str, loras: &[LoraInfo]) {
        if !self.enabled() {
            return;
        }
        let mut entries = self.entries.lock().unwrap_or_else(PoisonError::into_inner);
        entries.insert(
            model.to_string(),
            Entry {
                fetched: Instant::now(),
                loras: loras.to_vec(),
            },
        );
    }

    /// Drop one model's entry (e.g. after a failed fetch).
    pub fn remove(&self, model: &str) {
        let mut entries = self.entries.lock().unwrap_or_else(PoisonError::into_inner);
        entries.remove(model);
    }

    /// Drop every entry.
    pub fn clear(&self) {
        let mut entries = self.entries.lock().unwrap_or_else(PoisonError::into_inner);
        entries.clear();
    }
}

impl Default for LoraCache {
    fn default() -> Self {
        Self::new(Duration::from_secs(DEFAULT_TTL_SECS))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lora(path: &str) -> LoraInfo {
        LoraInfo {
            name: path.to_string(),
            path: path.to_string(),
            display_path: None,
        }
    }

    #[test]
    fn caches_and_expires() {
        let cache = LoraCache::new(Duration::from_secs(60));
        assert!(cache.get("m").is_none(), "empty cache misses");

        cache.put("m", &[lora("a.safetensors")]);
        assert_eq!(cache.get("m").unwrap().len(), 1);

        // Already-expired entry behaves like a miss.
        let stale = LoraCache::new(Duration::from_millis(1));
        stale.put("m", &[lora("a.safetensors")]);
        std::thread::sleep(Duration::from_millis(5));
        assert!(stale.get("m").is_none(), "expired entry must miss");
    }

    #[test]
    fn zero_ttl_disables_caching() {
        let cache = LoraCache::new(Duration::ZERO);
        cache.put("m", &[lora("a.safetensors")]);
        assert!(!cache.enabled());
        assert!(cache.get("m").is_none(), "ttl 0 must never serve a hit");
    }

    #[test]
    fn keys_are_per_model_and_clearable() {
        let cache = LoraCache::default();
        cache.put("a", &[lora("a1")]);
        cache.put("b", &[lora("b1"), lora("b2")]);
        assert_eq!(cache.get("a").unwrap().len(), 1);
        assert_eq!(cache.get("b").unwrap().len(), 2);

        cache.remove("a");
        assert!(cache.get("a").is_none());
        cache.clear();
        assert!(cache.get("b").is_none());
    }
}

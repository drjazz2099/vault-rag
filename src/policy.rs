//! Data classification and deterministic egress policy gate.
//!
//! Enforces strict privacy boundaries when swapping between local models (e.g. Ollama)
//! and frontier cloud models (e.g. Claude, Gemini, OpenAI).

use crate::sanitiser::{SanitisationMode, VaultStats};
use serde::{Deserialize, Serialize};
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
#[serde(rename_all = "lowercase")]
pub enum Classification {
    Public,
    Internal,
    Confidential,
    /// Strictly local-only: hard-blocked from ever being routed to a frontier model.
    Restricted,
}

impl Classification {
    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "public" => Classification::Public,
            "internal" => Classification::Internal,
            "confidential" | "sensitive" => Classification::Confidential,
            "restricted" | "local-only" | "local_only" | "secret" => Classification::Restricted,
            _ => Classification::Internal,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Classification::Public => "public",
            Classification::Internal => "internal",
            Classification::Confidential => "confidential",
            Classification::Restricted => "restricted",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EgressPolicy {
    /// Maximum document classification permitted for frontier providers (default: `Confidential`,
    /// meaning `Restricted` documents are always blocked from cloud egress).
    pub max_frontier_classification: Classification,
    /// Require deterministic sanitisation before calling any frontier provider (default: `true`).
    pub require_sanitisation_for_frontier: bool,
    /// Sanitisation mode applied when sanitising outbound payloads.
    pub sanitisation_mode: SanitisationMode,
    /// Custom confidential terms/codenames to pseudonymise alongside standard PII/secrets.
    pub custom_terms: Vec<String>,
}

impl Default for EgressPolicy {
    fn default() -> Self {
        Self {
            max_frontier_classification: Classification::Confidential,
            require_sanitisation_for_frontier: true,
            sanitisation_mode: SanitisationMode::Pseudonymise,
            custom_terms: Vec::new(),
        }
    }
}

impl EgressPolicy {
    /// Returns `Ok(())` if a chunk of `classification` may be sent to the target provider.
    pub fn evaluate_chunk(
        &self,
        classification: Classification,
        is_frontier: bool,
    ) -> Result<(), String> {
        if !is_frontier {
            return Ok(());
        }
        if classification > self.max_frontier_classification {
            return Err(format!(
                "blocked by egress policy: '{}' document cannot be sent to a frontier provider (max allowed: '{}')",
                classification.as_str(),
                self.max_frontier_classification.as_str()
            ));
        }
        if self.require_sanitisation_for_frontier && self.sanitisation_mode == SanitisationMode::Off
        {
            return Err(
                "blocked by egress policy: frontier providers require sanitisation (pseudonymise or redact)"
                    .to_string(),
            );
        }
        Ok(())
    }

    /// Returns the effective sanitisation mode for the target provider.
    pub fn effective_sanitisation_mode(
        &self,
        is_frontier: bool,
        force_sanitise: bool,
    ) -> SanitisationMode {
        if is_frontier && self.require_sanitisation_for_frontier {
            if self.sanitisation_mode == SanitisationMode::Off {
                SanitisationMode::Pseudonymise
            } else {
                self.sanitisation_mode
            }
        } else if force_sanitise {
            self.sanitisation_mode
        } else {
            SanitisationMode::Off
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BlockedChunkRecord {
    pub doc_path: String,
    pub title: String,
    pub classification: Classification,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AuditRecord {
    pub timestamp_unix: u64,
    pub provider: String,
    pub model: String,
    pub is_frontier: bool,
    pub sanitisation_mode: SanitisationMode,
    pub chunks_retrieved: usize,
    pub chunks_sent: usize,
    pub chunks_blocked: usize,
    pub vault_stats: VaultStats,
    pub egress_verified_clean: bool,
    pub rehydrated_locally: bool,
}

impl AuditRecord {
    pub fn now_unix() -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_restricted_documents_for_frontier_but_allows_local() {
        let policy = EgressPolicy::default();
        assert!(policy
            .evaluate_chunk(Classification::Restricted, false)
            .is_ok());
        assert!(policy
            .evaluate_chunk(Classification::Restricted, true)
            .is_err());
        assert!(policy
            .evaluate_chunk(Classification::Confidential, true)
            .is_ok());
    }

    #[test]
    fn blocks_unsanitised_frontier_calls() {
        let policy = EgressPolicy {
            sanitisation_mode: SanitisationMode::Off,
            ..EgressPolicy::default()
        };
        assert!(policy.evaluate_chunk(Classification::Public, true).is_err());
    }
}

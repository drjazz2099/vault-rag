//! `vault-rag` — Privacy-first local RAG framework with a deterministic reversible
//! sanitisation vault and egress policy gate for safely swapping local and frontier models.

pub mod chunker;
pub mod index;
pub mod pipeline;
pub mod policy;
pub mod provider;
pub mod sanitiser;
pub mod server;

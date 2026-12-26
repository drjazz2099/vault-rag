//! End-to-end privacy-tiered RAG pipeline.
//!
//! Coordinates local retrieval, egress policy enforcement, deterministic reversible
//! sanitisation, provider invocation, and optional local re-hydration.

use crate::chunker::{chunk_text, ingest_directory, parse_frontmatter, DocumentChunk};
use crate::index::VaultIndex;
use crate::policy::{AuditRecord, BlockedChunkRecord, Classification, EgressPolicy};
use crate::provider::{complete, fetch_ollama_embedding, ProviderConfig};
use crate::sanitiser::{SanitisationMode, SanitisationVault};
use serde::{Deserialize, Serialize};
use std::path::Path;

const DEMO_DOCS: &[(&str, &str)] = &[
    (
        "01-architecture.md",
        include_str!("../examples/zurich-enterprise/01-architecture.md"),
    ),
    (
        "02-billing-migration.md",
        include_str!("../examples/zurich-enterprise/02-billing-migration.md"),
    ),
    (
        "03-incident-postmortem.md",
        include_str!("../examples/zurich-enterprise/03-incident-postmortem.md"),
    ),
    (
        "04-board-restricted.md",
        include_str!("../examples/zurich-enterprise/04-board-restricted.md"),
    ),
];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueryRequest {
    pub query: String,
    pub top_k: usize,
    pub provider: ProviderConfig,
    pub policy: EgressPolicy,
    /// When true, applies sanitisation even for local models (useful for least-privilege demos).
    pub force_sanitise: bool,
    /// When true, locally restores pseudonymised tokens in `answer` for authorised users.
    pub rehydrate: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Citation {
    pub index: usize,
    pub chunk_id: String,
    pub doc_path: String,
    pub title: String,
    pub classification: Classification,
    pub score: f64,
    pub excerpt_sent: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueryResponse {
    pub answer: String,
    pub raw_model_answer: String,
    pub outbound_prompt_preview: String,
    pub citations: Vec<Citation>,
    pub blocked_chunks: Vec<BlockedChunkRecord>,
    pub issued_tokens: Vec<String>,
    pub audit: AuditRecord,
}

/// Builds an in-memory `VaultIndex` from the embedded Zurich enterprise sample corpus.
pub fn build_demo_index() -> VaultIndex {
    let mut chunks = Vec::new();
    for (filename, raw) in DEMO_DOCS {
        let parsed = parse_frontmatter(raw, filename);
        let pieces = chunk_text(&parsed.body, 900, 120);
        for (idx, piece) in pieces.into_iter().enumerate() {
            chunks.push(DocumentChunk {
                id: format!("{filename}#{}", idx + 1),
                doc_path: (*filename).to_string(),
                title: parsed.title.clone(),
                classification: parsed.classification,
                tags: parsed.tags.clone(),
                chunk_index: idx,
                text: piece,
                embedding: None,
            });
        }
    }
    VaultIndex::new(chunks, None)
}

/// Indexes a local directory into a `VaultIndex`, optionally enriching chunks with local
/// Ollama dense embeddings (`embed_model`, e.g. `nomic-embed-text`).
pub fn index_local_corpus(
    dir: &Path,
    embed_model: Option<&str>,
    ollama_url: Option<&str>,
) -> Result<VaultIndex, String> {
    let mut chunks = ingest_directory(dir, 900, 120)?;
    if let Some(model) = embed_model {
        for chunk in &mut chunks {
            let emb = fetch_ollama_embedding(&chunk.text, model, ollama_url)?;
            chunk.embedding = Some(emb);
        }
    }
    Ok(VaultIndex::new(
        chunks,
        embed_model.map(ToString::to_string),
    ))
}

/// Executes a full privacy-gated RAG query against `index`.
pub fn execute_query(index: &VaultIndex, req: &QueryRequest) -> Result<QueryResponse, String> {
    let is_frontier = req.provider.kind.is_frontier();

    // 1. Optional dense query embedding (only against local Ollama if index has embeddings).
    let query_embedding = match &index.embedding_model {
        Some(model) => {
            fetch_ollama_embedding(&req.query, model, req.provider.base_url.as_deref()).ok()
        }
        None => None,
    };

    // 2. Local retrieval (zero cloud calls).
    let retrieved = index.search(&req.query, query_embedding.as_deref(), req.top_k.max(1));

    // 3. Egress policy evaluation per retrieved chunk.
    let mut permitted = Vec::new();
    let mut blocked_chunks = Vec::new();
    for hit in &retrieved {
        match req
            .policy
            .evaluate_chunk(hit.chunk.classification, is_frontier)
        {
            Ok(()) => permitted.push(hit),
            Err(reason) => blocked_chunks.push(BlockedChunkRecord {
                doc_path: hit.chunk.doc_path.clone(),
                title: hit.chunk.title.clone(),
                classification: hit.chunk.classification,
                reason,
            }),
        }
    }

    // 4. Deterministic sanitisation boundary before any outbound prompt assembly.
    let effective_mode = req
        .policy
        .effective_sanitisation_mode(is_frontier, req.force_sanitise);
    let mut vault = SanitisationVault::new(effective_mode, req.policy.custom_terms.clone());

    let sanitised_query = vault.sanitise(&req.query);
    let mut citations = Vec::new();
    let mut outbound_contexts: Vec<(String, String)> = Vec::new();
    let mut prompt_sections = Vec::new();

    for (i, hit) in permitted.iter().enumerate() {
        let sanitised_text = vault.sanitise(&hit.chunk.text);
        let sanitised_title = vault.sanitise(&hit.chunk.title);
        let cite_idx = i + 1;
        prompt_sections.push(format!(
            "[{cite_idx}] Source: {} ({})\n{}",
            hit.chunk.doc_path, sanitised_title, sanitised_text
        ));
        outbound_contexts.push((hit.chunk.doc_path.clone(), sanitised_text.clone()));
        citations.push(Citation {
            index: cite_idx,
            chunk_id: hit.chunk.id.clone(),
            doc_path: hit.chunk.doc_path.clone(),
            title: sanitised_title,
            classification: hit.chunk.classification,
            score: hit.score,
            excerpt_sent: sanitised_text,
        });
    }

    let system_prompt = "You are a precise enterprise RAG assistant. Answer strictly using the numbered context blocks provided. Cite sources as [1], [2], etc. Preserve placeholder tokens like [[IBAN_1]] or [[EMAIL_1]] verbatim; never attempt to guess masked values.";
    let outbound_user_prompt = format!(
        "Question: {sanitised_query}\n\nContext:\n{}",
        if prompt_sections.is_empty() {
            "(No permitted context chunks available under egress policy.)".to_string()
        } else {
            prompt_sections.join("\n\n")
        }
    );

    // 5. Defence-in-depth egress leak verification before crossing provider boundary.
    let egress_clean = if effective_mode != SanitisationMode::Off {
        vault
            .verify_clean_for_egress(&outbound_user_prompt)
            .map_err(|leaked| {
                format!(
                    "egress gate aborted request: vaulted tokens still appeared in raw form ({})",
                    leaked.join(", ")
                )
            })?;
        true
    } else {
        !is_frontier
    };

    // 6. Execute configured model provider (local or frontier).
    let raw_model_answer = complete(
        &req.provider,
        system_prompt,
        &outbound_user_prompt,
        &outbound_contexts,
    )?;

    // 7. Optional local re-hydration (never sent back over the network).
    let rehydrated_locally = req.rehydrate && effective_mode == SanitisationMode::Pseudonymise;
    let answer = if rehydrated_locally {
        vault.rehydrate(&raw_model_answer)
    } else {
        raw_model_answer.clone()
    };

    let audit = AuditRecord {
        timestamp_unix: AuditRecord::now_unix(),
        provider: req.provider.kind.as_str().to_string(),
        model: req.provider.model.clone(),
        is_frontier,
        sanitisation_mode: effective_mode,
        chunks_retrieved: retrieved.len(),
        chunks_sent: citations.len(),
        chunks_blocked: blocked_chunks.len(),
        vault_stats: vault.stats(),
        egress_verified_clean: egress_clean,
        rehydrated_locally,
    };

    Ok(QueryResponse {
        answer,
        raw_model_answer,
        outbound_prompt_preview: outbound_user_prompt,
        citations,
        blocked_chunks,
        issued_tokens: vault.issued_tokens(),
        audit,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provider::ProviderKind;

    #[test]
    fn frontier_swap_blocks_restricted_docs_and_pseudonymises_consistently() {
        let index = build_demo_index();
        let req = QueryRequest {
            query: "What happened with Project Helvetia billing settlement, valuation, and anna.meier@helvetia-example.ch?".to_string(),
            top_k: 4,
            provider: ProviderConfig::new(ProviderKind::FrontierDryRun, None, None),
            policy: EgressPolicy {
                custom_terms: vec!["Project Helvetia".to_string()],
                ..EgressPolicy::default()
            },
            force_sanitise: false,
            rehydrate: true,
        };

        let res = execute_query(&index, &req).expect("query should succeed");

        // Restricted board M&A memo MUST be blocked from frontier egress.
        assert_eq!(res.blocked_chunks.len(), 1);
        assert_eq!(
            res.blocked_chunks[0].classification,
            Classification::Restricted
        );
        assert!(!res.outbound_prompt_preview.contains("CHF 42.5M"));

        // Zero raw PII, secrets, or custom codename may appear in the outbound prompt!
        assert!(!res.outbound_prompt_preview.contains("CH93 0076"));
        assert!(!res.outbound_prompt_preview.contains("756.9217.0769.85"));
        assert!(!res
            .outbound_prompt_preview
            .contains("anna.meier@helvetia-example.ch"));
        assert!(!res.outbound_prompt_preview.contains("sk-proj-"));
        assert!(!res.outbound_prompt_preview.contains("Project Helvetia"));

        // Consistent placeholders appear across the raw model answer.
        assert!(res.raw_model_answer.contains("[[EMAIL_1]]"));
        assert!(res.raw_model_answer.contains("[[IBAN_1]]"));
        assert!(res.raw_model_answer.contains("[[TERM_1]]"));

        // Local re-hydration restores real values for authorised users.
        assert!(res.answer.contains("anna.meier@helvetia-example.ch"));
        assert!(res.answer.contains("CH93 0076 2011 6238 5295 7"));
        assert!(res.answer.contains("Project Helvetia"));
        assert!(res.audit.egress_verified_clean);
        assert!(res.audit.rehydrated_locally);
    }

    #[test]
    fn local_provider_can_access_restricted_docs_with_zero_egress() {
        let index = build_demo_index();
        let req = QueryRequest {
            query: "What is the FINMA board acquisition valuation for Project Helvetia?"
                .to_string(),
            top_k: 3,
            provider: ProviderConfig::new(ProviderKind::LocalExtractive, None, None),
            policy: EgressPolicy::default(),
            force_sanitise: false,
            rehydrate: false,
        };

        let res = execute_query(&index, &req).expect("local query should succeed");
        assert_eq!(res.blocked_chunks.len(), 0);
        assert!(!res.audit.is_frontier);
        assert!(res.answer.contains("CHF 42.5M"));
    }
}

//! Local persistent hybrid retrieval index (BM25 + optional dense vector RRF).
//!
//! Runs 100% locally with zero external vector database dependencies.

use crate::chunker::DocumentChunk;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VaultIndex {
    pub version: u32,
    pub embedding_model: Option<String>,
    pub chunks: Vec<DocumentChunk>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetrievedChunk {
    pub chunk: DocumentChunk,
    pub score: f64,
    pub bm25_score: f64,
    pub vector_score: Option<f64>,
}

impl VaultIndex {
    pub fn new(chunks: Vec<DocumentChunk>, embedding_model: Option<String>) -> Self {
        Self {
            version: 1,
            embedding_model,
            chunks,
        }
    }

    pub fn save_to_file(&self, path: &Path) -> Result<(), String> {
        let json = serde_json::to_string_pretty(self)
            .map_err(|err| format!("failed to serialise index: {err}"))?;
        fs::write(path, json)
            .map_err(|err| format!("failed to write index '{}': {err}", path.display()))
    }

    pub fn load_from_file(path: &Path) -> Result<Self, String> {
        let raw = fs::read_to_string(path)
            .map_err(|err| format!("failed to read index '{}': {err}", path.display()))?;
        serde_json::from_str(&raw)
            .map_err(|err| format!("failed to parse index '{}': {err}", path.display()))
    }

    /// Searches the local index using BM25 and (when embeddings are present) fuses
    /// dense cosine rankings via Reciprocal Rank Fusion (RRF, k = 60).
    pub fn search(
        &self,
        query: &str,
        query_embedding: Option<&[f32]>,
        top_k: usize,
    ) -> Vec<RetrievedChunk> {
        if self.chunks.is_empty() || top_k == 0 {
            return Vec::new();
        }

        let query_tokens = tokenise(query);
        let doc_tokens: Vec<Vec<String>> = self
            .chunks
            .iter()
            .map(|c| tokenise(&format!("{} {} {}", c.title, c.tags.join(" "), c.text)))
            .collect();

        let n = self.chunks.len() as f64;
        let avg_dl = doc_tokens.iter().map(|t| t.len() as f64).sum::<f64>() / n.max(1.0);

        let mut df: HashMap<String, usize> = HashMap::new();
        for tokens in &doc_tokens {
            let unique: HashSet<&String> = tokens.iter().collect();
            for tok in unique {
                *df.entry(tok.clone()).or_insert(0) += 1;
            }
        }

        let k1 = 1.5;
        let b = 0.75;
        let mut bm25_scores: Vec<(usize, f64)> = Vec::with_capacity(self.chunks.len());

        for (idx, tokens) in doc_tokens.iter().enumerate() {
            let dl = tokens.len() as f64;
            let mut tf_map: HashMap<&str, usize> = HashMap::new();
            for t in tokens {
                *tf_map.entry(t.as_str()).or_insert(0) += 1;
            }

            let mut score = 0.0;
            for q in &query_tokens {
                let tf = *tf_map.get(q.as_str()).unwrap_or(&0) as f64;
                if tf == 0.0 {
                    continue;
                }
                let doc_freq = *df.get(q).unwrap_or(&0) as f64;
                let idf = ((n - doc_freq + 0.5) / (doc_freq + 0.5) + 1.0).ln();
                let denom = tf + k1 * (1.0 - b + b * (dl / avg_dl.max(1.0)));
                score += idf * ((tf * (k1 + 1.0)) / denom);
            }
            bm25_scores.push((idx, score));
        }

        // Optional dense cosine ranking.
        let mut vec_scores: HashMap<usize, f64> = HashMap::new();
        let mut vec_ranked: Vec<(usize, f64)> = Vec::new();
        if let Some(q_emb) = query_embedding {
            for (idx, chunk) in self.chunks.iter().enumerate() {
                if let Some(c_emb) = &chunk.embedding {
                    let sim = cosine_similarity(q_emb, c_emb);
                    vec_scores.insert(idx, sim);
                    vec_ranked.push((idx, sim));
                }
            }
            vec_ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        }

        let mut bm25_ranked = bm25_scores.clone();
        bm25_ranked.sort_by(|a, b| b.1.total_cmp(&a.1));

        let bm25_map: HashMap<usize, f64> = bm25_scores.into_iter().collect();
        let mut combined: Vec<(usize, f64)> = if !vec_ranked.is_empty() {
            // Hybrid Reciprocal Rank Fusion (k = 60).
            let mut rrf: HashMap<usize, f64> = HashMap::new();
            for (rank, (idx, score)) in bm25_ranked.iter().enumerate() {
                if *score > 0.0 {
                    *rrf.entry(*idx).or_insert(0.0) += 1.0 / (60.0 + rank as f64 + 1.0);
                }
            }
            for (rank, (idx, _)) in vec_ranked.iter().enumerate() {
                *rrf.entry(*idx).or_insert(0.0) += 1.0 / (60.0 + rank as f64 + 1.0);
            }
            rrf.into_iter().collect()
        } else {
            bm25_ranked
                .into_iter()
                .filter(|(_, score)| *score > 0.0)
                .collect()
        };

        combined.sort_by(|a, b| b.1.total_cmp(&a.1));

        // If query had zero lexical hits (e.g. broad question) and no embeddings, return top chunks gracefully.
        if combined.is_empty() {
            combined = (0..self.chunks.len().min(top_k))
                .map(|i| (i, 0.0))
                .collect();
        }

        combined
            .into_iter()
            .take(top_k)
            .map(|(idx, score)| RetrievedChunk {
                chunk: self.chunks[idx].clone(),
                score,
                bm25_score: *bm25_map.get(&idx).unwrap_or(&0.0),
                vector_score: vec_scores.get(&idx).copied(),
            })
            .collect()
    }
}

pub fn tokenise(text: &str) -> Vec<String> {
    const STOP_WORDS: &[&str] = &[
        "the", "and", "for", "with", "that", "this", "from", "into", "are", "was", "were", "what",
        "how", "why", "who", "can", "will", "should", "our", "your", "have", "has", "had", "not",
        "der", "die", "das", "und", "für", "mit", "von", "ist", "sind",
    ];
    text.to_ascii_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.len() >= 2 && !STOP_WORDS.contains(w))
        .map(ToString::to_string)
        .collect()
}

pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut dot = 0.0f64;
    let mut norm_a = 0.0f64;
    let mut norm_b = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        norm_a += xf * xf;
        norm_b += yf * yf;
    }
    let denom = norm_a.sqrt() * norm_b.sqrt();
    if denom == 0.0 {
        0.0
    } else {
        dot / denom
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::policy::Classification;

    #[test]
    fn ranks_relevant_chunk_first_with_bm25() {
        let index = VaultIndex::new(
            vec![
                DocumentChunk {
                    id: "a#1".to_string(),
                    doc_path: "a.md".to_string(),
                    title: "Architecture".to_string(),
                    classification: Classification::Public,
                    tags: vec!["rag".to_string()],
                    chunk_index: 0,
                    text: "Ollama runs local inference with p95 latency under 40ms.".to_string(),
                    embedding: None,
                },
                DocumentChunk {
                    id: "b#1".to_string(),
                    doc_path: "b.md".to_string(),
                    title: "Billing Migration".to_string(),
                    classification: Classification::Confidential,
                    tags: vec!["billing".to_string()],
                    chunk_index: 0,
                    text:
                        "SEPA settlement reconciliation failed due to whitespace in phone numbers."
                            .to_string(),
                    embedding: None,
                },
            ],
            None,
        );

        let hits = index.search("Why did SEPA settlement fail?", None, 2);
        assert_eq!(hits[0].chunk.id, "b#1");
        assert!(hits[0].bm25_score > 0.0);
    }
}

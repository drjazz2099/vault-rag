//! Local document loader, YAML frontmatter classifier, and overlapping text chunker.

use crate::policy::Classification;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DocumentChunk {
    pub id: String,
    pub doc_path: String,
    pub title: String,
    pub classification: Classification,
    pub tags: Vec<String>,
    pub chunk_index: usize,
    pub text: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embedding: Option<Vec<f32>>,
}

#[derive(Debug, Clone)]
pub struct ParsedDocument {
    pub title: String,
    pub classification: Classification,
    pub tags: Vec<String>,
    pub body: String,
}

const SUPPORTED_EXTENSIONS: &[&str] = &["md", "markdown", "txt", "json", "csv", "rs", "py", "ts"];

/// Recursively reads supported text documents under `dir` and splits them into chunks.
pub fn ingest_directory(
    dir: &Path,
    max_chunk_chars: usize,
    overlap_chars: usize,
) -> Result<Vec<DocumentChunk>, String> {
    if !dir.exists() {
        return Err(format!(
            "corpus directory does not exist: {}",
            dir.display()
        ));
    }

    let mut files = Vec::new();
    collect_files(dir, &mut files)?;
    files.sort();

    let mut chunks = Vec::new();
    for file in files {
        let raw = fs::read_to_string(&file)
            .map_err(|err| format!("failed to read '{}': {err}", file.display()))?;
        let rel = file
            .strip_prefix(dir)
            .unwrap_or(&file)
            .display()
            .to_string();
        let fallback_title = file
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("Untitled")
            .to_string();
        let parsed = parse_frontmatter(&raw, &fallback_title);
        let pieces = chunk_text(&parsed.body, max_chunk_chars, overlap_chars);

        for (idx, piece) in pieces.into_iter().enumerate() {
            chunks.push(DocumentChunk {
                id: format!("{}#{}", rel, idx + 1),
                doc_path: rel.clone(),
                title: parsed.title.clone(),
                classification: parsed.classification,
                tags: parsed.tags.clone(),
                chunk_index: idx,
                text: piece,
                embedding: None,
            });
        }
    }

    Ok(chunks)
}

fn collect_files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    let entries =
        fs::read_dir(dir).map_err(|err| format!("failed to list '{}': {err}", dir.display()))?;
    for entry in entries {
        let entry = entry.map_err(|err| format!("failed to read directory entry: {err}"))?;
        let path = entry.path();
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if name_str.starts_with('.') || name_str == "target" || name_str == "node_modules" {
            continue;
        }
        if path.is_dir() {
            collect_files(&path, out)?;
        } else if path.is_file() {
            let ext = path
                .extension()
                .and_then(|e| e.to_str())
                .map(|e| e.to_ascii_lowercase())
                .unwrap_or_default();
            if SUPPORTED_EXTENSIONS.contains(&ext.as_str()) {
                out.push(path);
            }
        }
    }
    Ok(())
}

/// Parses optional leading YAML frontmatter (`title`, `classification`, `tags`).
pub fn parse_frontmatter(raw: &str, fallback_title: &str) -> ParsedDocument {
    let mut title = fallback_title.to_string();
    let mut classification = Classification::Internal;
    let mut tags = Vec::new();
    let mut body = raw.to_string();

    let trimmed = raw.trim_start();
    if let Some(after_open) = trimmed.strip_prefix("---") {
        if let Some(rest_after_nl) = after_open
            .strip_prefix('\n')
            .or_else(|| after_open.strip_prefix("\r\n"))
        {
            if let Some(close_idx) = rest_after_nl.find("\n---") {
                let header = &rest_after_nl[..close_idx];
                let remainder = &rest_after_nl[close_idx + 4..];
                body = remainder.trim_start_matches(['\r', '\n']).to_string();

                for line in header.lines() {
                    if let Some((k, v)) = line.split_once(':') {
                        let key = k.trim().to_ascii_lowercase();
                        let val = v.trim().trim_matches(['"', '\'']);
                        match key.as_str() {
                            "title" if !val.is_empty() => title = val.to_string(),
                            "classification" | "sensitivity" | "privacy" => {
                                classification = Classification::parse(val);
                            }
                            "tags" => {
                                tags = val
                                    .trim_matches(['[', ']'])
                                    .split(',')
                                    .map(|t| t.trim().trim_matches(['"', '\'']).to_string())
                                    .filter(|t| !t.is_empty())
                                    .collect();
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
    }

    ParsedDocument {
        title,
        classification,
        tags,
        body,
    }
}

/// Splits text into paragraph-aware overlapping chunks bounded by `max_chars`.
pub fn chunk_text(text: &str, max_chars: usize, overlap_chars: usize) -> Vec<String> {
    let max_c = max_chars.max(120);
    let overlap = overlap_chars.min(max_c / 3);
    let paragraphs: Vec<&str> = text
        .split("\n\n")
        .map(str::trim)
        .filter(|p| !p.is_empty())
        .collect();

    if paragraphs.is_empty() {
        return Vec::new();
    }

    let mut chunks = Vec::new();
    let mut current = String::new();

    for para in paragraphs {
        if current.is_empty() {
            current.push_str(para);
        } else if current.chars().count() + para.chars().count() + 2 <= max_c {
            current.push_str("\n\n");
            current.push_str(para);
        } else {
            chunks.push(current.clone());
            let tail = tail_chars(&current, overlap);
            current = if tail.is_empty() {
                para.to_string()
            } else {
                format!("{tail}\n\n{para}")
            };
        }

        while current.chars().count() > max_c {
            let split_at = find_char_boundary(&current, max_c);
            let head = current[..split_at].trim().to_string();
            let rest = current[split_at..].trim().to_string();
            if !head.is_empty() {
                chunks.push(head);
            }
            if rest.is_empty() {
                current.clear();
                break;
            }
            current = rest;
        }
    }

    if !current.trim().is_empty() {
        chunks.push(current.trim().to_string());
    }

    chunks
}

fn tail_chars(s: &str, n: usize) -> String {
    if n == 0 {
        return String::new();
    }
    let chars: Vec<char> = s.chars().collect();
    if chars.len() <= n {
        return s.to_string();
    }
    chars[chars.len() - n..]
        .iter()
        .collect::<String>()
        .trim()
        .to_string()
}

fn find_char_boundary(s: &str, max_chars: usize) -> usize {
    let mut byte_idx = s.len();
    for (count, (pos, _)) in s.char_indices().enumerate() {
        if count == max_chars {
            byte_idx = pos;
            break;
        }
    }
    // Prefer breaking at whitespace near the boundary.
    if let Some(ws) = s[..byte_idx].rfind(char::is_whitespace) {
        if ws > byte_idx / 2 {
            return ws;
        }
    }
    byte_idx
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_frontmatter_classification_and_tags() {
        let doc = parse_frontmatter(
            "---\ntitle: Board Memo\nclassification: restricted\ntags: [board, m&a]\n---\n\nSecret body.",
            "fallback",
        );
        assert_eq!(doc.title, "Board Memo");
        assert_eq!(doc.classification, Classification::Restricted);
        assert_eq!(doc.tags, vec!["board", "m&a"]);
        assert_eq!(doc.body, "Secret body.");
    }
}

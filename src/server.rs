//! Zero-dependency localhost HTTP server hosting the Vault-RAG Privacy Workbench UI.

use crate::index::VaultIndex;
use crate::pipeline::{execute_query, QueryRequest};
use crate::policy::{Classification, EgressPolicy};
use crate::provider::{ProviderConfig, ProviderKind};
use crate::sanitiser::SanitisationMode;
use serde::Deserialize;
use serde_json::json;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};

const WORKBENCH_HTML: &str = include_str!("../ui/index.html");

#[derive(Debug, Deserialize)]
struct ApiQueryBody {
    query: String,
    #[serde(default = "default_top_k")]
    top_k: usize,
    #[serde(default = "default_provider")]
    provider: String,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    sanitisation_mode: Option<String>,
    #[serde(default)]
    custom_terms: Vec<String>,
    #[serde(default)]
    force_sanitise: bool,
    #[serde(default = "default_true")]
    rehydrate: bool,
}

fn default_top_k() -> usize {
    4
}
fn default_provider() -> String {
    "frontier-dry-run".to_string()
}
fn default_true() -> bool {
    true
}

/// Runs the local-only workbench HTTP server bound strictly to `127.0.0.1:<port>`.
pub fn serve_workbench(index: VaultIndex, port: u16) -> Result<(), String> {
    let addr = format!("127.0.0.1:{port}");
    let listener = TcpListener::bind(&addr)
        .map_err(|err| format!("failed to bind localhost workbench on {addr}: {err}"))?;

    println!("vault-rag Privacy Workbench listening on http://{addr}");
    println!(
        "Loaded {} chunks locally. Press Ctrl+C to stop.",
        index.chunks.len()
    );

    for incoming in listener.incoming() {
        let Ok(stream) = incoming else {
            continue;
        };
        if let Err(err) = handle_connection(stream, &index) {
            eprintln!("[workbench] request error: {err}");
        }
    }
    Ok(())
}

fn handle_connection(mut stream: TcpStream, index: &VaultIndex) -> Result<(), String> {
    let mut reader = BufReader::new(stream.try_clone().map_err(|e| e.to_string())?);
    let mut request_line = String::new();
    reader
        .read_line(&mut request_line)
        .map_err(|e| format!("read request line: {e}"))?;
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or("GET");
    let path = parts.next().unwrap_or("/");

    let mut content_length: usize = 0;
    loop {
        let mut header_line = String::new();
        reader
            .read_line(&mut header_line)
            .map_err(|e| format!("read header: {e}"))?;
        let trimmed = header_line.trim();
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                content_length = v.trim().parse().unwrap_or(0);
            }
        }
    }

    let mut body = vec![0u8; content_length.min(1_048_576)];
    if !body.is_empty() {
        reader
            .read_exact(&mut body)
            .map_err(|e| format!("read body: {e}"))?;
    }

    match (method, path) {
        ("GET", "/") | ("GET", "/index.html") => write_response(
            &mut stream,
            "200 OK",
            "text/html; charset=utf-8",
            WORKBENCH_HTML.as_bytes(),
        ),
        ("GET", "/api/docs") => {
            let docs: Vec<_> = index
                .chunks
                .iter()
                .map(|c| {
                    json!({
                        "id": c.id,
                        "doc_path": c.doc_path,
                        "title": c.title,
                        "classification": c.classification,
                        "tags": c.tags,
                        "chars": c.text.len(),
                    })
                })
                .collect();
            let payload = serde_json::to_vec(&json!({ "ok": true, "chunks": docs }))
                .unwrap_or_else(|_| b"{}".to_vec());
            write_response(&mut stream, "200 OK", "application/json", &payload)
        }
        ("POST", "/api/query") => {
            let parsed: ApiQueryBody = match serde_json::from_slice(&body) {
                Ok(b) => b,
                Err(err) => {
                    let payload = serde_json::to_vec(
                        &json!({ "ok": false, "error": format!("invalid JSON: {err}") }),
                    )
                    .unwrap_or_default();
                    return write_response(
                        &mut stream,
                        "400 Bad Request",
                        "application/json",
                        &payload,
                    );
                }
            };

            let kind = match ProviderKind::parse(&parsed.provider) {
                Ok(k) => k,
                Err(err) => {
                    let payload = serde_json::to_vec(&json!({ "ok": false, "error": err }))
                        .unwrap_or_default();
                    return write_response(
                        &mut stream,
                        "400 Bad Request",
                        "application/json",
                        &payload,
                    );
                }
            };

            let sanitisation_mode = match parsed.sanitisation_mode.as_deref() {
                Some("redact") => SanitisationMode::Redact,
                Some("off") => SanitisationMode::Off,
                _ => SanitisationMode::Pseudonymise,
            };

            let req = QueryRequest {
                query: parsed.query,
                top_k: parsed.top_k,
                provider: ProviderConfig::new(kind, parsed.model, None),
                policy: EgressPolicy {
                    max_frontier_classification: Classification::Confidential,
                    require_sanitisation_for_frontier: true,
                    sanitisation_mode,
                    custom_terms: parsed.custom_terms,
                },
                force_sanitise: parsed.force_sanitise,
                rehydrate: parsed.rehydrate,
            };

            match execute_query(index, &req) {
                Ok(res) => {
                    let payload = serde_json::to_vec(&json!({ "ok": true, "result": res }))
                        .unwrap_or_default();
                    write_response(&mut stream, "200 OK", "application/json", &payload)
                }
                Err(err) => {
                    let payload = serde_json::to_vec(&json!({ "ok": false, "error": err }))
                        .unwrap_or_default();
                    write_response(
                        &mut stream,
                        "422 Unprocessable Entity",
                        "application/json",
                        &payload,
                    )
                }
            }
        }
        _ => write_response(
            &mut stream,
            "404 Not Found",
            "application/json",
            br#"{"ok":false,"error":"not found"}"#,
        ),
    }
}

fn write_response(
    stream: &mut TcpStream,
    status: &str,
    content_type: &str,
    body: &[u8],
) -> Result<(), String> {
    let header = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream
        .write_all(header.as_bytes())
        .and_then(|_| stream.write_all(body))
        .and_then(|_| stream.flush())
        .map_err(|e| format!("write response: {e}"))
}

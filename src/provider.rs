//! Swappable local and frontier LLM providers + optional Ollama embeddings.
//!
//! Every provider explicitly declares `is_frontier()` so the egress policy gate
//! always knows whether prompts are staying on localhost or crossing a cloud boundary.

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum ProviderKind {
    /// Zero-dependency offline grounded extractive answerer (default for demos & CI).
    LocalExtractive,
    /// Local Ollama server (`http://127.0.0.1:11434`).
    Ollama,
    /// Local OpenAI-compatible server (e.g. llama.cpp, LM Studio, vLLM on localhost).
    LocalOpenAi,
    /// Frontier dry-run simulator: runs full sanitisation + egress gate and shows exact wire payload without making a network call.
    FrontierDryRun,
    /// OpenAI cloud API (`OPENAI_API_KEY`).
    OpenAi,
    /// Anthropic Claude API (`ANTHROPIC_API_KEY`).
    Anthropic,
    /// Google Gemini API (`GEMINI_API_KEY`).
    Gemini,
}

impl ProviderKind {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "local" | "local-extractive" | "extractive" => Ok(ProviderKind::LocalExtractive),
            "ollama" => Ok(ProviderKind::Ollama),
            "local-openai" | "llama.cpp" | "lmstudio" => Ok(ProviderKind::LocalOpenAi),
            "frontier-dry-run" | "dry-run" | "frontier" => Ok(ProviderKind::FrontierDryRun),
            "openai" => Ok(ProviderKind::OpenAi),
            "anthropic" | "claude" => Ok(ProviderKind::Anthropic),
            "gemini" | "google" => Ok(ProviderKind::Gemini),
            other => Err(format!(
                "unknown provider '{other}'; expected local-extractive, ollama, local-openai, frontier-dry-run, openai, anthropic, or gemini"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            ProviderKind::LocalExtractive => "local-extractive",
            ProviderKind::Ollama => "ollama",
            ProviderKind::LocalOpenAi => "local-openai",
            ProviderKind::FrontierDryRun => "frontier-dry-run",
            ProviderKind::OpenAi => "openai",
            ProviderKind::Anthropic => "anthropic",
            ProviderKind::Gemini => "gemini",
        }
    }

    /// True if prompts cross a non-local / third-party frontier cloud boundary.
    pub fn is_frontier(self) -> bool {
        matches!(
            self,
            ProviderKind::FrontierDryRun
                | ProviderKind::OpenAi
                | ProviderKind::Anthropic
                | ProviderKind::Gemini
        )
    }

    pub fn default_model(self) -> &'static str {
        match self {
            ProviderKind::LocalExtractive => "extractive-bm25-v1",
            ProviderKind::Ollama => "llama3.2",
            ProviderKind::LocalOpenAi => "local-model",
            ProviderKind::FrontierDryRun => "frontier-preview",
            ProviderKind::OpenAi => "gpt-4o-mini",
            ProviderKind::Anthropic => "claude-3-5-sonnet-latest",
            ProviderKind::Gemini => "gemini-2.5-flash",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProviderConfig {
    pub kind: ProviderKind,
    pub model: String,
    pub base_url: Option<String>,
}

impl ProviderConfig {
    pub fn new(kind: ProviderKind, model: Option<String>, base_url: Option<String>) -> Self {
        Self {
            kind,
            model: model
                .filter(|m| !m.trim().is_empty())
                .unwrap_or_else(|| kind.default_model().to_string()),
            base_url,
        }
    }
}

/// Requests a dense embedding vector from a local Ollama server.
pub fn fetch_ollama_embedding(
    text: &str,
    model: &str,
    base_url: Option<&str>,
) -> Result<Vec<f32>, String> {
    let host = base_url
        .map(ToString::to_string)
        .or_else(|| std::env::var("OLLAMA_HOST").ok())
        .unwrap_or_else(|| "http://127.0.0.1:11434".to_string());
    let url = format!("{}/api/embeddings", host.trim_end_matches('/'));

    let resp = ureq::post(&url)
        .send_json(json!({
            "model": model,
            "prompt": text,
        }))
        .map_err(|err| format!("Ollama embedding request failed ({url}): {err}"))?;

    let val: Value = resp
        .into_json()
        .map_err(|err| format!("invalid JSON from Ollama embeddings: {err}"))?;
    let arr = val
        .get("embedding")
        .and_then(|v| v.as_array())
        .ok_or_else(|| "Ollama embedding response missing 'embedding' array".to_string())?;

    Ok(arr
        .iter()
        .filter_map(|n| n.as_f64().map(|f| f as f32))
        .collect())
}

/// Calls the configured local or frontier provider with a system prompt and user prompt.
pub fn complete(
    config: &ProviderConfig,
    system_prompt: &str,
    user_prompt: &str,
    sanitised_contexts: &[(String, String)],
) -> Result<String, String> {
    match config.kind {
        ProviderKind::LocalExtractive => Ok(extractive_answer(sanitised_contexts, false)),
        ProviderKind::FrontierDryRun => Ok(extractive_answer(sanitised_contexts, true)),
        ProviderKind::Ollama => call_ollama(config, system_prompt, user_prompt),
        ProviderKind::LocalOpenAi => call_openai_compat(config, system_prompt, user_prompt, false),
        ProviderKind::OpenAi => call_openai_compat(config, system_prompt, user_prompt, true),
        ProviderKind::Anthropic => call_anthropic(config, system_prompt, user_prompt),
        ProviderKind::Gemini => call_gemini(config, system_prompt, user_prompt),
    }
}

fn extractive_answer(contexts: &[(String, String)], is_frontier_preview: bool) -> String {
    if contexts.is_empty() {
        return "No permitted context chunks were available to answer this query under the current egress policy.".to_string();
    }

    let header = if is_frontier_preview {
        "Frontier dry-run synthesis (using ONLY the sanitised context permitted across the egress boundary):"
    } else {
        "Local grounded summary (zero network egress):"
    };

    let mut lines = vec![header.to_string(), String::new()];
    for (idx, (source, text)) in contexts.iter().enumerate() {
        let compact = text
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty() && !l.starts_with('#'))
            .take(3)
            .collect::<Vec<_>>()
            .join(" ");
        lines.push(format!("[{}] ({source}): {compact}", idx + 1));
    }
    lines.join("\n")
}

fn call_ollama(
    config: &ProviderConfig,
    system_prompt: &str,
    user_prompt: &str,
) -> Result<String, String> {
    let host = config
        .base_url
        .clone()
        .or_else(|| std::env::var("OLLAMA_HOST").ok())
        .unwrap_or_else(|| "http://127.0.0.1:11434".to_string());
    let url = format!("{}/api/chat", host.trim_end_matches('/'));

    let resp = ureq::post(&url)
        .send_json(json!({
            "model": config.model,
            "stream": false,
            "messages": [
                { "role": "system", "content": system_prompt },
                { "role": "user", "content": user_prompt }
            ]
        }))
        .map_err(|err| format!("Ollama request failed ({url}): {err}"))?;

    let val: Value = resp
        .into_json()
        .map_err(|err| format!("invalid JSON from Ollama: {err}"))?;
    val.pointer("/message/content")
        .and_then(|v| v.as_str())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "Ollama response missing message.content".to_string())
}

fn call_openai_compat(
    config: &ProviderConfig,
    system_prompt: &str,
    user_prompt: &str,
    require_api_key: bool,
) -> Result<String, String> {
    let base = config
        .base_url
        .clone()
        .or_else(|| {
            if require_api_key {
                std::env::var("OPENAI_BASE_URL").ok()
            } else {
                std::env::var("LOCAL_OPENAI_URL").ok()
            }
        })
        .unwrap_or_else(|| {
            if require_api_key {
                "https://api.openai.com/v1".to_string()
            } else {
                "http://127.0.0.1:8080/v1".to_string()
            }
        });
    let url = format!("{}/chat/completions", base.trim_end_matches('/'));

    let mut req = ureq::post(&url);
    if let Ok(key) = std::env::var("OPENAI_API_KEY") {
        let trimmed = key.trim();
        if !trimmed.is_empty() {
            req = req.set("Authorization", &format!("Bearer {trimmed}"));
        } else if require_api_key {
            return Err("OPENAI_API_KEY is empty".to_string());
        }
    } else if require_api_key {
        return Err("OPENAI_API_KEY must be set to use provider 'openai'".to_string());
    }

    let resp = req
        .send_json(json!({
            "model": config.model,
            "temperature": 0.2,
            "messages": [
                { "role": "system", "content": system_prompt },
                { "role": "user", "content": user_prompt }
            ]
        }))
        .map_err(|err| format!("OpenAI-compatible request failed ({url}): {err}"))?;

    let val: Value = resp
        .into_json()
        .map_err(|err| format!("invalid JSON from OpenAI-compatible endpoint: {err}"))?;
    val.pointer("/choices/0/message/content")
        .and_then(|v| v.as_str())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "OpenAI-compatible response missing choices[0].message.content".to_string())
}

fn call_anthropic(
    config: &ProviderConfig,
    system_prompt: &str,
    user_prompt: &str,
) -> Result<String, String> {
    let key = std::env::var("ANTHROPIC_API_KEY")
        .map_err(|_| "ANTHROPIC_API_KEY must be set to use provider 'anthropic'".to_string())?;
    let base = config
        .base_url
        .clone()
        .unwrap_or_else(|| "https://api.anthropic.com".to_string());
    let url = format!("{}/v1/messages", base.trim_end_matches('/'));

    let resp = ureq::post(&url)
        .set("x-api-key", key.trim())
        .set("anthropic-version", "2023-06-01")
        .send_json(json!({
            "model": config.model,
            "max_tokens": 1024,
            "system": system_prompt,
            "messages": [
                { "role": "user", "content": user_prompt }
            ]
        }))
        .map_err(|err| format!("Anthropic request failed: {err}"))?;

    let val: Value = resp
        .into_json()
        .map_err(|err| format!("invalid JSON from Anthropic: {err}"))?;
    val.pointer("/content/0/text")
        .and_then(|v| v.as_str())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "Anthropic response missing content[0].text".to_string())
}

fn call_gemini(
    config: &ProviderConfig,
    system_prompt: &str,
    user_prompt: &str,
) -> Result<String, String> {
    let key = std::env::var("GEMINI_API_KEY")
        .map_err(|_| "GEMINI_API_KEY must be set to use provider 'gemini'".to_string())?;
    let base = config
        .base_url
        .clone()
        .unwrap_or_else(|| "https://generativelanguage.googleapis.com".to_string());
    let url = format!(
        "{}/v1beta/models/{}:generateContent?key={}",
        base.trim_end_matches('/'),
        config.model,
        key.trim()
    );

    let resp = ureq::post(&url)
        .send_json(json!({
            "systemInstruction": {
                "parts": [{ "text": system_prompt }]
            },
            "contents": [{
                "role": "user",
                "parts": [{ "text": user_prompt }]
            }]
        }))
        .map_err(|err| format!("Gemini request failed: {err}"))?;

    let val: Value = resp
        .into_json()
        .map_err(|err| format!("invalid JSON from Gemini: {err}"))?;
    val.pointer("/candidates/0/content/parts/0/text")
        .and_then(|v| v.as_str())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "Gemini response missing candidates[0].content.parts[0].text".to_string())
}

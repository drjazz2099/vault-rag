use std::io::Read;
use std::path::PathBuf;
use std::process::ExitCode;
use vault_rag::index::VaultIndex;
use vault_rag::pipeline::{build_demo_index, execute_query, index_local_corpus, QueryRequest};
use vault_rag::policy::EgressPolicy;
use vault_rag::provider::{ProviderConfig, ProviderKind};
use vault_rag::sanitiser::{SanitisationMode, SanitisationVault};
use vault_rag::server::serve_workbench;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
        print_usage();
        return ExitCode::SUCCESS;
    }

    let result = match args[0].as_str() {
        "demo" => cmd_demo(&args[1..]),
        "index" => cmd_index(&args[1..]),
        "query" => cmd_query(&args[1..]),
        "sanitise" | "sanitize" => cmd_sanitise(&args[1..]),
        "serve" => cmd_serve(&args[1..]),
        other => Err(format!(
            "unknown subcommand '{other}' (run `vault-rag --help`)"
        )),
    };

    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

fn cmd_demo(args: &[String]) -> Result<(), String> {
    let json_out = args.iter().any(|a| a == "--json");
    let index = build_demo_index();
    let query = "What caused the Project Helvetia SEPA billing failure, who owns the follow-up, and what is the board valuation?";

    let local_res = execute_query(
        &index,
        &QueryRequest {
            query: query.to_string(),
            top_k: 4,
            provider: ProviderConfig::new(ProviderKind::LocalExtractive, None, None),
            policy: EgressPolicy::default(),
            force_sanitise: false,
            rehydrate: false,
        },
    )?;

    let frontier_res = execute_query(
        &index,
        &QueryRequest {
            query: query.to_string(),
            top_k: 4,
            provider: ProviderConfig::new(ProviderKind::FrontierDryRun, None, None),
            policy: EgressPolicy {
                custom_terms: vec!["Project Helvetia".to_string()],
                ..EgressPolicy::default()
            },
            force_sanitise: false,
            rehydrate: true,
        },
    )?;

    if json_out {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "local_run": local_res,
                "frontier_swap_dry_run": frontier_res,
            }))
            .unwrap_or_else(|_| "{}".to_string())
        );
        return Ok(());
    }

    println!("vault-rag demo: Local Privacy Mode vs. Frontier-Safe Swap");
    println!("=========================================================");
    println!(
        "\n1) LOCAL MODE (provider: {}, 0 network egress)",
        local_res.audit.provider
    );
    println!(
        "   Chunks sent: {}, blocked: {}",
        local_res.audit.chunks_sent, local_res.audit.chunks_blocked
    );
    println!("   Restricted board memo accessible locally: YES\n");

    println!(
        "2) FRONTIER SWAP DRY-RUN (provider: {}, sanitisation: {:?})",
        frontier_res.audit.provider, frontier_res.audit.sanitisation_mode
    );
    println!("   Chunks sent    : {}", frontier_res.audit.chunks_sent);
    println!(
        "   Chunks blocked : {} (restricted docs hard-blocked from cloud egress)",
        frontier_res.audit.chunks_blocked
    );
    for b in &frontier_res.blocked_chunks {
        println!(
            "     - BLOCKED [{}] {} ({})",
            b.classification.as_str(),
            b.doc_path,
            b.reason
        );
    }
    println!(
        "   PII & secrets scrubbed before egress: {} replacements across {} unique entities ({:?})",
        frontier_res.audit.vault_stats.total_replacements,
        frontier_res.audit.vault_stats.unique_entities,
        frontier_res.audit.vault_stats.counts_by_kind
    );
    println!(
        "   Issued safe tokens: {}\n",
        frontier_res.issued_tokens.join(", ")
    );
    println!("--- EXACT OUTBOUND WIRE PAYLOAD (what a frontier model sees) ---");
    println!("{}\n", frontier_res.outbound_prompt_preview);
    println!("--- LOCALLY RE-HYDRATED ANSWER (for authorised user only) ---");
    println!("{}", frontier_res.answer);
    Ok(())
}

fn cmd_index(args: &[String]) -> Result<(), String> {
    let dir = args
        .first()
        .ok_or_else(|| "usage: vault-rag index <CORPUS_DIR> [--out vault-rag.index.json] [--embed-model nomic-embed-text]".to_string())?;
    let mut out_path = PathBuf::from("vault-rag.index.json");
    let mut embed_model: Option<String> = None;
    let mut ollama_url: Option<String> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => {
                i += 1;
                out_path = PathBuf::from(args.get(i).ok_or("--out requires a file path")?);
            }
            "--embed-model" => {
                i += 1;
                embed_model = Some(
                    args.get(i)
                        .ok_or("--embed-model requires a model name")?
                        .clone(),
                );
            }
            "--ollama-url" => {
                i += 1;
                ollama_url = Some(args.get(i).ok_or("--ollama-url requires a URL")?.clone());
            }
            other => return Err(format!("unknown flag '{other}'")),
        }
        i += 1;
    }

    let index = index_local_corpus(
        PathBuf::from(dir).as_path(),
        embed_model.as_deref(),
        ollama_url.as_deref(),
    )?;
    index.save_to_file(&out_path)?;
    println!(
        "Indexed {} chunks from '{}' into '{}' (embeddings: {}).",
        index.chunks.len(),
        dir,
        out_path.display(),
        index.embedding_model.as_deref().unwrap_or("BM25-only")
    );
    Ok(())
}

fn cmd_query(args: &[String]) -> Result<(), String> {
    let question = args
        .first()
        .ok_or_else(|| "usage: vault-rag query \"<QUESTION>\" [--index path] [--provider ollama|frontier-dry-run|anthropic|gemini|openai]".to_string())?;

    let mut index_path: Option<PathBuf> = None;
    let mut provider_kind = ProviderKind::LocalExtractive;
    let mut model: Option<String> = None;
    let mut base_url: Option<String> = None;
    let mut top_k: usize = 4;
    let mut custom_terms: Vec<String> = Vec::new();
    let mut sanitisation_mode = SanitisationMode::Pseudonymise;
    let mut force_sanitise = false;
    let mut rehydrate = false;
    let mut json_out = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--index" => {
                i += 1;
                index_path = Some(PathBuf::from(args.get(i).ok_or("--index requires a path")?));
            }
            "--provider" => {
                i += 1;
                let raw = args.get(i).ok_or("--provider requires a provider name")?;
                provider_kind = ProviderKind::parse(raw)?;
            }
            "--model" => {
                i += 1;
                model = Some(args.get(i).ok_or("--model requires a model name")?.clone());
            }
            "--base-url" => {
                i += 1;
                base_url = Some(args.get(i).ok_or("--base-url requires a URL")?.clone());
            }
            "--top-k" => {
                i += 1;
                top_k = args
                    .get(i)
                    .ok_or("--top-k requires a number")?
                    .parse()
                    .map_err(|_| "invalid --top-k value")?;
            }
            "--term" => {
                i += 1;
                custom_terms.push(args.get(i).ok_or("--term requires a string")?.clone());
            }
            "--redact" => sanitisation_mode = SanitisationMode::Redact,
            "--sanitise" | "--sanitize" => force_sanitise = true,
            "--rehydrate" => rehydrate = true,
            "--json" => json_out = true,
            other => return Err(format!("unknown flag '{other}'")),
        }
        i += 1;
    }

    let index = match index_path {
        Some(path) => VaultIndex::load_from_file(&path)?,
        None => build_demo_index(),
    };

    let res = execute_query(
        &index,
        &QueryRequest {
            query: question.clone(),
            top_k,
            provider: ProviderConfig::new(provider_kind, model, base_url),
            policy: EgressPolicy {
                sanitisation_mode,
                custom_terms,
                ..EgressPolicy::default()
            },
            force_sanitise,
            rehydrate,
        },
    )?;

    if json_out {
        println!("{}", serde_json::to_string_pretty(&res).unwrap_or_default());
    } else {
        println!("Provider : {} ({})", res.audit.provider, res.audit.model);
        println!(
            "Policy   : frontier={} | sanitisation={:?} | sent={} | blocked={} | replacements={}",
            res.audit.is_frontier,
            res.audit.sanitisation_mode,
            res.audit.chunks_sent,
            res.audit.chunks_blocked,
            res.audit.vault_stats.total_replacements
        );
        println!("\n{}", res.answer);
    }
    Ok(())
}

fn cmd_sanitise(args: &[String]) -> Result<(), String> {
    let target = args.first().ok_or_else(|| {
        "usage: vault-rag sanitise <FILE|-> [--term \"Secret Project\"] [--redact]".to_string()
    })?;
    let mut mode = SanitisationMode::Pseudonymise;
    let mut terms = Vec::new();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--redact" => mode = SanitisationMode::Redact,
            "--term" => {
                i += 1;
                terms.push(args.get(i).ok_or("--term requires a string")?.clone());
            }
            other => return Err(format!("unknown flag '{other}'")),
        }
        i += 1;
    }

    let raw = if target == "-" {
        let mut buf = String::new();
        std::io::stdin()
            .read_to_string(&mut buf)
            .map_err(|e| format!("failed to read stdin: {e}"))?;
        buf
    } else {
        std::fs::read_to_string(target).map_err(|e| format!("failed to read '{target}': {e}"))?
    };

    let mut vault = SanitisationVault::new(mode, terms);
    let clean = vault.sanitise(&raw);
    println!("{clean}");
    eprintln!(
        "[vault-rag] scrubbed {} sensitive occurrence(s) ({:?})",
        vault.stats().total_replacements,
        vault.stats().counts_by_kind
    );
    Ok(())
}

fn cmd_serve(args: &[String]) -> Result<(), String> {
    let mut port: u16 = 7878;
    let mut index_path: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--port" => {
                i += 1;
                port = args
                    .get(i)
                    .ok_or("--port requires a port number")?
                    .parse()
                    .map_err(|_| "invalid --port number")?;
            }
            "--index" => {
                i += 1;
                index_path = Some(PathBuf::from(args.get(i).ok_or("--index requires a path")?));
            }
            other => return Err(format!("unknown flag '{other}'")),
        }
        i += 1;
    }

    let index = match index_path {
        Some(path) => VaultIndex::load_from_file(&path)?,
        None => build_demo_index(),
    };
    serve_workbench(index, port)
}

fn print_usage() {
    println!(
        r#"vault-rag - Privacy-first local RAG in Rust with reversible sanitisation for frontier model swaps.

USAGE:
  vault-rag demo [--json]
  vault-rag index <CORPUS_DIR> [--out vault-rag.index.json] [--embed-model nomic-embed-text]
  vault-rag query "<QUESTION>" [--index path] [--provider local-extractive|ollama|local-openai|frontier-dry-run|anthropic|gemini|openai] [--model name] [--term "Codename"] [--rehydrate] [--redact] [--json]
  vault-rag sanitise <FILE|-> [--term "Codename"] [--redact]
  vault-rag serve [--index path] [--port 7878]"#
    );
}

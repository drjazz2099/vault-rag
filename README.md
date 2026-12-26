# vault-rag

[![CI](https://github.com/drjazz2099/vault-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/drjazz2099/vault-rag/actions/workflows/ci.yml)

A privacy-first local Retrieval-Augmented Generation (RAG) framework written in Rust, featuring a **deterministic reversible sanitisation vault** and **egress policy gate** so teams can default to local models (Ollama / llama.cpp) and safely swap in frontier cloud models (Claude, Gemini, OpenAI) without leaking sensitive documents or PII.

## Why This Exists

Regulated enterprises (banking, insurance, healthcare, public sector) face a recurring trade-off with AI:

- **Local models** keep data on-premises, but sometimes lack the reasoning depth of frontier models on complex cross-document synthesis.
- **Frontier models** reason better, but raw document chunks contain IBANs, Swiss AHV/AVS numbers, payment cards, emails, phone numbers, API tokens, and confidential project codenames.
- **One-way redaction (`[REDACTED]`)** destroys entity co-reference across chunks, degrading answer quality.

`vault-rag` solves this by putting a **deterministic, checksum-validated, reversible sanitisation vault** and a **classification egress gate** between your local retriever and any swappable LLM provider.

## Architecture

```mermaid
flowchart LR
    Docs["Local Corpus (.md/.txt/.json)"] --> Ingest["Chunker + Frontmatter Classifier"]
    Ingest --> Index["Local Hybrid Index (BM25 + Optional Ollama Embeddings)"]
    Query["User Query"] --> Index
    Index --> Gate{"Egress Policy Gate"}
    Gate -->|"Local Provider (Ollama / llama.cpp)"| LocalLLM["Local Model (0 External Egress)"]
    Gate -->|"Frontier Provider + Restricted Doc"| Block["Hard Blocked + Audit Record"]
    Gate -->|"Frontier Provider + Permitted Doc"| Vault["Reversible Sanitisation Vault"]
    Vault -->|"[[IBAN_1]], [[EMAIL_1]], [[TERM_1]]"| Verify["Pre-Flight Leak Check"]
    Verify --> FrontierLLM["Frontier LLM (Claude / Gemini / OpenAI)"]
    FrontierLLM --> Rehydrate["Optional Local Re-hydration"]
    LocalLLM --> Out["Cited Answer + Compliance Audit JSON"]
    Rehydrate --> Out
```

## Privacy & Sanitisation Guarantees

| Layer | Mechanism | Purpose |
| --- | --- | --- |
| **Document Classification** | YAML frontmatter (`public`, `internal`, `confidential`, `restricted`) | Hard-blocks `restricted` (`local-only`) files from ever leaving the machine to any frontier provider |
| **Checksum-Validated PII** | ISO 7064 `mod-97` IBAN, Swiss EAN-13 AHV/AVS (`756.XXXX.XXXX.XX`), Luhn payment cards | Prevents false positives on order IDs and random digits while reliably catching real identifiers |
| **Credentials & Custom Terms** | API keys (`sk-`, `ghp_`, `AIza`, `AKIA`), JWTs, emails, international phones, custom codenames | Keeps secrets and confidential client/project names out of third-party prompts |
| **Consistent Pseudonymisation** | Request-scoped `SanitisationVault` (`[[EMAIL_1]]`, `[[IBAN_1]]`, `[[TERM_1]]`) | Preserves cross-document reasoning across multiple chunks while hiding raw values |
| **Pre-Flight Egress Gate** | `verify_clean_for_egress` defence-in-depth scan | Aborts outbound calls if any raw vaulted token survives in the assembled prompt |
| **Optional Local Re-hydration** | In-memory reverse lookup (never serialised or logged) | Restores real values locally for authorised operators while audit logs stay clean |

## Quick Start

### 1. Run the Built-in Zurich Enterprise Privacy Demo (Zero External Services Needed)

Shows a side-by-side run comparing **Local Mode** (can read `restricted` board memos with zero network egress) against **Frontier Swap Dry-Run** (hard-blocks the `restricted` board memo, pseudonymises IBAN/AHV/email/secret/project codename consistently across chunks, and re-hydrates locally):

```bash
cargo run -- demo
```

### 2. Launch the Localhost Privacy Workbench UI

```bash
cargo run -- serve --port 7878
# Open http://127.0.0.1:7878
```

Toggle live between local and frontier providers, add custom confidential terms, and inspect the exact outbound wire payload alongside the blocked chunks and compliance audit JSON.

### 3. Index Your Own Local Folder

```bash
# Pure local BM25 (zero dependencies)
cargo run -- index ./examples/zurich-enterprise --out my.index.json

# Hybrid BM25 + local Ollama dense embeddings (Reciprocal Rank Fusion)
cargo run -- index ./examples/zurich-enterprise --out my.index.json --embed-model nomic-embed-text
```

### 4. Query Locally with Ollama, or Swap to a Frontier Model Safely

```bash
# 100% local inference via Ollama (zero external egress)
cargo run -- query "Why did SEPA settlement fail?" \
  --index my.index.json \
  --provider ollama \
  --model llama3.2

# Swap to Anthropic Claude / Google Gemini / OpenAI through the sanitisation vault
GEMINI_API_KEY=... cargo run -- query "Why did SEPA settlement fail?" \
  --index my.index.json \
  --provider gemini \
  --term "Project Helvetia" \
  --rehydrate
```

### 5. Standalone Document Sanitiser CLI

```bash
cargo run -- sanitise examples/zurich-enterprise/02-billing-migration.md --term "Project Helvetia"
```

## Licence

MIT, Jazz Kang.

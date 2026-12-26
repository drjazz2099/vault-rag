---
title: Platform Architecture Overview
classification: public
tags: [architecture, rag, observability]
---

# Platform Architecture Overview

Our Zurich engineering platform runs a hybrid retrieval pipeline for internal engineering playbooks and customer support runbooks.

- Default inference runs locally on Ollama (`llama3.2` or `qwen2.5`) so operational notes never leave our premises.
- All ingestion pipelines run deterministic PII checks before indexing or external egress.
- Latency targets: p95 retrieval under 40ms on local BM25 + vector hybrid indices.

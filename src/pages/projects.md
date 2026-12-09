---
layout: ../layouts/AboutLayout.astro
title: "Projects"
description: "Open-source tools, research, and AI systems built by Darin Kishore."
activeNav: "projects"
---

Things I've built over the past two years across AI evaluation, agent infrastructure, and Rust tooling. Short writeups for the private and research projects are going up here weekly.

## Open Source

- **[beads-rs](https://github.com/delightful-ai/beads-rs)** — A distributed work-item database and daemon in Rust for agent swarms, using git refs as the sync layer. 12-crate workspace with CRDT state, WAL + SQLite indexing, and Stateright model-checked sync.
- **[leaven](https://github.com/delightful-ai/leaven)** — Rust + Python optimization library for agent artifacts (prompts, skills, `AGENTS.md`, harnesses) with durable run storage and Harbor eval integration.
- **[DSRs](https://github.com/delightful-ai/DSRs)** — High-performance Rust rewrite of DSPy for typed language-model programs *(co-authored)*.
- **[fishy-zsh](https://github.com/darinkishore/fishy-zsh)** — Exact Fish 4.9 interactive UX inside `zsh` via two persistent patched `fish` coprocess servers and a Nix Home Manager module.
- **[raql](https://github.com/delightful-ai/raql)** — A query language for `rust-analyzer` with an agent- and developer-friendly frontend.
- **[mcp-evals-cli](https://github.com/darinkishore/mcp-evals-cli)** & **[mcptesting](https://github.com/darinkishore/mcptesting)** — Early CLI trace viewer and automated testing prototypes for Model Context Protocol servers.

## Systems & Research (Writeups In Progress)

- **Self-modifying multi-machine agent harness** — Daily-driver coding agent platform with copy-on-write per-agent plugin isolation (`jj-lib`), a persistent WASM TypeScript REPL (`djs` fork with placed `Span` editing and heap snapshots), and cross-machine execution.
- **Slay the Spire 2 headless engine & continual-learning eval** — Build-time IL-baked CoreCLR headless host running `sts2.dll` without Godot (byte-identical replay determinism across hundreds of games) plus multi-iteration learner/student evaluation runs.
- **Production agent evaluation (Delightful, 2025–2026)** — Production trace monitoring and compliance evaluation for voice and tool-use agents: multi-source verbatim evidence linking (`TextQuoteSelector`), behavioral issue clustering, and single-click dismissal-to-exception cascades for cutting LLM-judge false positives.
- **Emory NLP Lab — DSM-5 criterion verification (2023–2025)** — Undergraduate research advised by Dr. Jinho Choi. Structured 3-stage LLM extraction and rubric-verification pipeline for ambiguous mental-health Reddit posts, lifting category subset accuracy from 44% (1-pass) to 92% (3-pass).

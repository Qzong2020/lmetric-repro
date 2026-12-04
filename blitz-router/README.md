# BlitzScale Router

Distributed LLM inference router written in Rust. Routes client requests to backend **yaullm** engines (a patched vLLM) over HTTP+SSE, manages KV cache state via RadixTree prefix matching, and dynamically scales replicas.

## Build

Install the system build dependencies first:

```bash
# openEuler
sudo dnf install -y gcc gcc-c++ make cmake perl pkgconf openssl-devel

# Debian / Ubuntu
sudo apt-get install -y build-essential cmake perl pkg-config libssl-dev
```

The pinned Rust toolchain is selected automatically by rustup. Cargo is
configured to prefer dependencies compatible with that toolchain when resolving
a new lockfile. If an existing lockfile selects packages requiring a newer Rust
version, run `cargo update` once to resolve compatible versions.

```bash
# Default build (lmetric scheduling policy)
cargo build -p router --features lmetric-q

# Pick any other policy by swapping the feature
cargo build -p router --features bounded-most-hit-q
cargo build -p router --features aibrix-q
```

See `router/Cargo.toml` for the full list of policy feature flags.

## Run

End-to-end tests (router + yaullm + request-sim orchestration) live in the [MetricsTestRunner](https://github.com/blitz-serving/MetricsTestRunner) repo, not here.

## Docs

Full docs: <https://blitz-serving.github.io/blitzscale-doc/>

## Project Structure

```
blitz-router/
├── router/             # Rust router (~14,000 LOC)
├── radixtree/          # Patricia trie crate (production + verified L0 + lowering bench ladder)
├── policy-dsl/         # Scheduling-policy DSL proc-macro
├── request-sim/        # Request simulator (git submodule)
└── docs/               # Documentation
```

## Related Projects

- **[yaullm](https://github.com/blitz-serving/yaullm)** — Patched vLLM engine with step-level SSE metrics

## Acknowledgements

These projects incorporate code from **Text Generation Inference (TGI)**
<https://github.com/huggingface/text-generation-inference>
Copyright 2022-present Hugging Face Inc.
Licensed under the **Apache License, Version 2.0**.
The full license text is provided in `LICENSES/Apache-2.0.txt`.
Modification details in `NOTICE` and individual source files.

### Experimental Ascend request events

The local vLLM-Ascend 0.23.0 request/execution prototype uses versioned SSE,
with CPU synthetic replay validation and no KV mutation export or NPU result.
See [scope, configuration and tests](docs/ascend-request-events.md).

### Dynamo v1.1.0 routing baseline

The `dynamo-q` feature embeds the official v1.1.0 CPU selector and active-sequence tracker in the existing Ascend Router. It uses aggregated routing, pending-prefill accounting, shared prompt-block deduplication and upstream tie selection. Official Rust sources and Apache-2.0 notices are preserved in [vendor/dynamo-v1.1.0](vendor/dynamo-v1.1.0/UPSTREAM.json); transport, confirmed cache events and queues remain local.

Use the schema-2 [v1.1.0 profile](../configs/policy_ports/dynamo_v1_1_0.json). Archived schema-1 profiles remain available for historical binaries and are rejected by the new binary. See [alignment and four-card validation](../docs/dynamo_v1_1_0_alignment_2026-11-04.md) for current test status and scope.

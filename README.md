# Disaggregated evaluation tools

- [Pagoda](evals/pagoda/) runs a serial, screenshot-guided Pi coding evaluation against a local llama.cpp backend.
- [Terminal-Bench 2.1 and latency benchmarks](evals/terminal2.1/) contains the Harbor connector, paired reporting, batching and TTFT clients, and earlier B200 and RTX 5090 measurements.

Keep server builds and model weights outside Git. Store private run metadata, transcripts, logs, images and model outputs under `.cache/` or `runs/`. The project uses the ODP fork of llama.cpp. The backend is built separately.

<!-- pagoda:start -->
## Pagoda on RTX 5090

**0/12 runs complete** as of 2026-12-29 14:44 UTC. Each run has a 132,000-token context limit and no time limit.

Runs share one GPU and run sequentially. In-flight context includes the counted prompt. Generated tokens update when each response ends. Task time includes tools and browser work.

| Qwen3.8-27B + MTP | Effort | Status | Turn | Context | Left | Generated | Task h:mm:ss | Replay |
|---|---|---|---:|---:|---:|---:|---:|---|
| IQ2_XS + NVFP4 | low | in flight | 64 | 118,963 | 13,037 | 86,168 | 0:38:08 | - |
| IQ2_XS + NVFP4 | medium | pending | - | - | - | - | - | - |
| IQ2_XS + NVFP4 | xhigh | pending | - | - | - | - | - | - |
| IQ2_XS | low | pending | - | - | - | - | - | - |
| IQ2_XS | medium | pending | - | - | - | - | - | - |
| IQ2_XS | xhigh | pending | - | - | - | - | - | - |
| IQ3_XXS | low | pending | - | - | - | - | - | - |
| IQ3_XXS | medium | pending | - | - | - | - | - | - |
| IQ3_XXS | xhigh | pending | - | - | - | - | - | - |
| IQ3_S | low | pending | - | - | - | - | - | - |
| IQ3_S | medium | pending | - | - | - | - | - | - |
| IQ3_S | xhigh | pending | - | - | - | - | - | - |
<!-- pagoda:end -->

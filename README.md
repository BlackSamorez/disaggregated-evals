# Disaggregated evaluation tools

- [Pagoda](evals/pagoda/) runs a serial, screenshot-guided Pi coding evaluation against a local llama.cpp backend.
- [Terminal-Bench 2.1 and latency benchmarks](evals/terminal2.1/) contains the Harbor connector, paired reporting, batching and TTFT clients, and earlier B200 and RTX 5090 measurements.

Keep server builds and model weights outside Git. Store private run metadata, transcripts, logs, images and model outputs under `.cache/` or `runs/`. The project uses the ODP fork of llama.cpp. The backend is built separately.

<!-- pagoda:start -->
## Pagoda on RTX 5090

**1/12 runs complete** as of 2026-12-29 14:52 UTC. Each run has a 132,000-token context limit and no time limit.

Runs share one GPU and run sequentially. In-flight context includes the counted prompt. Generated tokens update when each response ends. Task time includes tools and browser work.

| Qwen3.8-27B + MTP | Effort | Status | Turn | Context | Left | Generated | Task h:mm:ss | Replay |
|---|---|---|---:|---:|---:|---:|---:|---|
| IQ2_XS + NVFP4 | low | finished | 71 | 125,109 | 6,891 | 88,901 | 0:45:51 | [Final](results/pagoda-mtp2/odp-low.png) / [MP4](results/pagoda-mtp2/odp-low.mp4) |
| IQ2_XS + NVFP4 | medium | in flight | 1 | 2,015 | 129,985 | 0 | 0:00:06 | - |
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

Metrics for completed runs in CSV format  [summary](results/pagoda-mtp2/summary.csv) | [turns](results/pagoda-mtp2/turns.csv)
<!-- pagoda:end -->

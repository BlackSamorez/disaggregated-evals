# Disaggregated evaluation tools

- [Pagoda](evals/pagoda/) runs a serial, screenshot-guided Pi coding evaluation against a local llama.cpp backend.
- [Terminal-Bench 2.1 and latency benchmarks](evals/terminal2.1/) contains the Harbor connector, paired reporting, batching and TTFT clients, and earlier B200 and RTX 5090 measurements.

Keep server builds and model weights outside Git. Store private run metadata, transcripts, logs, images and model outputs under `.cache/` or `runs/`. The project uses the ODP fork of llama.cpp. The backend is built separately.

[Read the RTX 5090 results and timing breakdown](results/pagoda-mtp2-ctx1/). All 24 configurations use one recurrent checkpoint per slot. The starting weights and all four training checkpoints are evaluated with their own decoder.

<!-- refresh:start -->
## NVFP4 refresh training

Updated 2026-12-31 19:33 UTC. Each of four rounds samples 6,400 rollouts and then runs 50 optimizer steps. Completed rollouts exclude failed attempts. Last loss is the loss at the latest completed optimizer step.

| Decoder | Phase | B200 GPUs | Round | Round attempts | Total attempts | Completed rollouts | Steps | Last loss |
|---|---|---|---:|---:|---:|---:|---:|---:|
| IQ2_XS | export verified | - | 4/4 | 6,400/6,400 | 25,600/25,600 | 21,063 | 200/200 | 0.05188 |
| IQ2_S | export verified | - | 4/4 | 6,400/6,400 | 25,600/25,600 | 21,072 | 200/200 | 0.05151 |
| IQ3_XXS | export verified | - | 4/4 | 6,400/6,400 | 25,600/25,600 | 21,270 | 200/200 | 0.03287 |
| IQ3_S | export verified | - | 4/4 | 6,400/6,400 | 25,600/25,600 | 21,259 | 200/200 | 0.02387 |

Pagoda runs on a separate RTX 5090 as each checkpoint becomes available.
<!-- refresh:end -->

The [IQ2_S xhigh control](results/pagoda-mtp2-ctx1/#interpreting-the-captures) needed five manual interrupts of infinite loops in generated tools. Its 20.30 minutes include 4.47 minutes in those calls.

<!-- pagoda:start -->
## Pagoda on RTX 5090

**72/72 runs complete** as of 2026-12-31 19:33 UTC. Each run has a 132,000-token context limit and no time limit.

Numbers in parentheses are decoder-specific optimizer updates. Step 0 uses the actual starting projections from the earlier IQ2_XXS refresh. Step 200 is the final export.

Runs use one GPU sequentially. Context shows the latest confirmed count, including the prompt during generation. Generated is cumulative across responses. It can exceed the context limit when a later request omits truncated reasoning. Cache hits count follow-ups that reused a prefix.

All times are in **minutes**. Prefill and decode cover completed responses. Tools include browser captures during calls. Total is agent wall time including overhead and excluding model loading.

| Qwen3.8-27B + MTP | Effort | Status | Turn | Context | Generated | Cache hits | Prefill | Decode | Tools | Total | Replay |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| IQ2_XS | low | budget exhausted | 94 | 131,899 | 89,190 | 93/93 | 0.60 | 9.17 | 1.11 | 11.13 | [Final](results/pagoda-mtp2-ctx1/decoder-low.png) / [MP4](results/pagoda-mtp2-ctx1/decoder-low.mp4) |
| IQ2_XS | medium | finished | 65 | 98,987 | 69,262 | 64/64 | 0.53 | 6.75 | 3.41 | 10.91 | [Final](results/pagoda-mtp2-ctx1/decoder-medium.png) / [MP4](results/pagoda-mtp2-ctx1/decoder-medium.mp4) |
| IQ2_XS | xhigh | finished | 36 | 87,515 | 75,092 | 35/35 | 0.36 | 7.10 | 4.78 | 12.34 | [Final](results/pagoda-mtp2-ctx1/decoder-xhigh.png) / [MP4](results/pagoda-mtp2-ctx1/decoder-xhigh.mp4) |
| IQ2_XS + NVFP4 (0) | low | finished | 71 | 119,730 | 117,543 | 70/70 | 3.75 | 11.61 | 13.63 | 30.34 | [Final](results/pagoda-mtp2-ctx1/odp_step0-low.png) / [MP4](results/pagoda-mtp2-ctx1/odp_step0-low.mp4) |
| IQ2_XS + NVFP4 (0) | medium | budget exhausted | 71 | 132,000 | 96,270 | 70/70 | 3.13 | 9.94 | 1.56 | 14.82 | [Final](results/pagoda-mtp2-ctx1/odp_step0-medium.png) / [MP4](results/pagoda-mtp2-ctx1/odp_step0-medium.mp4) |
| IQ2_XS + NVFP4 (0) | xhigh | finished | 97 | 130,156 | 148,712 | 96/96 | 4.33 | 14.68 | 5.43 | 24.95 | [Final](results/pagoda-mtp2-ctx1/odp_step0-xhigh.png) / [MP4](results/pagoda-mtp2-ctx1/odp_step0-xhigh.mp4) |
| IQ2_XS + NVFP4 (50) | low | finished | 42 | 75,110 | 64,821 | 41/41 | 2.11 | 5.98 | 6.19 | 14.43 | [Final](results/pagoda-mtp2-ctx1/odp_step50-low.png) / [MP4](results/pagoda-mtp2-ctx1/odp_step50-low.mp4) |
| IQ2_XS + NVFP4 (50) | medium | finished | 80 | 131,095 | 88,975 | 79/79 | 4.32 | 9.13 | 23.59 | 37.49 | [Final](results/pagoda-mtp2-ctx1/odp_step50-medium.png) / [MP4](results/pagoda-mtp2-ctx1/odp_step50-medium.mp4) |
| IQ2_XS + NVFP4 (50) | xhigh | finished | 72 | 105,117 | 172,575 | 71/71 | 3.72 | 16.51 | 28.14 | 48.98 | [Final](results/pagoda-mtp2-ctx1/odp_step50-xhigh.png) / [MP4](results/pagoda-mtp2-ctx1/odp_step50-xhigh.mp4) |
| IQ2_XS + NVFP4 (100) | low | finished | 20 | 49,700 | 37,767 | 19/19 | 1.27 | 3.48 | 3.98 | 8.80 | [Final](results/pagoda-mtp2-ctx1/odp_step100-low.png) / [MP4](results/pagoda-mtp2-ctx1/odp_step100-low.mp4) |
| IQ2_XS + NVFP4 (100) | medium | finished | 37 | 50,315 | 28,200 | 36/36 | 1.79 | 2.58 | 3.92 | 8.41 | [Final](results/pagoda-mtp2-ctx1/odp_step100-medium.png) / [MP4](results/pagoda-mtp2-ctx1/odp_step100-medium.mp4) |
| IQ2_XS + NVFP4 (100) | xhigh | finished | 33 | 72,725 | 98,680 | 32/32 | 1.60 | 9.34 | 3.31 | 14.34 | [Final](results/pagoda-mtp2-ctx1/odp_step100-xhigh.png) / [MP4](results/pagoda-mtp2-ctx1/odp_step100-xhigh.mp4) |
| IQ2_XS + NVFP4 (150) | low | finished | 19 | 54,960 | 43,457 | 18/18 | 0.97 | 4.02 | 1.32 | 6.36 | [Final](results/pagoda-mtp2-ctx1/odp_step150-low.png) / [MP4](results/pagoda-mtp2-ctx1/odp_step150-low.mp4) |
| IQ2_XS + NVFP4 (150) | medium | finished | 56 | 130,623 | 96,954 | 55/55 | 2.90 | 10.20 | 4.65 | 18.00 | [Final](results/pagoda-mtp2-ctx1/odp_step150-medium.png) / [MP4](results/pagoda-mtp2-ctx1/odp_step150-medium.mp4) |
| IQ2_XS + NVFP4 (150) | xhigh | finished | 57 | 116,625 | 130,453 | 56/56 | 3.16 | 13.04 | 13.11 | 29.61 | [Final](results/pagoda-mtp2-ctx1/odp_step150-xhigh.png) / [MP4](results/pagoda-mtp2-ctx1/odp_step150-xhigh.mp4) |
| IQ2_XS + NVFP4 (200) | low | finished | 19 | 70,846 | 51,807 | 18/18 | 1.16 | 4.80 | 3.34 | 9.37 | [Final](results/pagoda-mtp2-ctx1/odp-low.png) / [MP4](results/pagoda-mtp2-ctx1/odp-low.mp4) |
| IQ2_XS + NVFP4 (200) | medium | finished | 31 | 69,020 | 50,642 | 30/30 | 1.70 | 4.74 | 3.94 | 10.52 | [Final](results/pagoda-mtp2-ctx1/odp-medium.png) / [MP4](results/pagoda-mtp2-ctx1/odp-medium.mp4) |
| IQ2_XS + NVFP4 (200) | xhigh | budget exhausted | 65 | 131,882 | 200,552 | 64/64 | 3.07 | 20.12 | 17.88 | 41.31 | [Final](results/pagoda-mtp2-ctx1/odp-xhigh.png) / [MP4](results/pagoda-mtp2-ctx1/odp-xhigh.mp4) |
| IQ2_S | low | finished | 28 | 46,385 | 30,247 | 27/27 | 0.18 | 2.87 | 5.59 | 8.77 | [Final](results/pagoda-mtp2-ctx1/iq2_s-low.png) / [MP4](results/pagoda-mtp2-ctx1/iq2_s-low.mp4) |
| IQ2_S | medium | finished | 11 | 34,274 | 25,848 | 10/10 | 0.09 | 2.35 | 0.72 | 3.20 | [Final](results/pagoda-mtp2-ctx1/iq2_s-medium.png) / [MP4](results/pagoda-mtp2-ctx1/iq2_s-medium.mp4) |
| IQ2_S | xhigh | budget exhausted | 81 | 132,000 | 138,164 | 80/80 | 0.72 | 14.12 | 5.28 | 20.30 | [Final](results/pagoda-mtp2-ctx1/iq2_s-xhigh.png) / [MP4](results/pagoda-mtp2-ctx1/iq2_s-xhigh.mp4) |
| IQ2_S + NVFP4 (0) | low | finished | 36 | 63,485 | 45,946 | 35/35 | 2.08 | 4.33 | 22.53 | 29.17 | [Final](results/pagoda-mtp2-ctx1/odp_iq2_s_step0-low.png) / [MP4](results/pagoda-mtp2-ctx1/odp_iq2_s_step0-low.mp4) |
| IQ2_S + NVFP4 (0) | medium | finished | 38 | 90,733 | 72,098 | 37/37 | 2.07 | 7.04 | 21.23 | 30.49 | [Final](results/pagoda-mtp2-ctx1/odp_iq2_s_step0-medium.png) / [MP4](results/pagoda-mtp2-ctx1/odp_iq2_s_step0-medium.mp4) |
| IQ2_S + NVFP4 (0) | xhigh | budget exhausted | 74 | 132,000 | 155,466 | 73/73 | 3.13 | 16.30 | 2.01 | 21.62 | [Final](results/pagoda-mtp2-ctx1/odp_iq2_s_step0-xhigh.png) / [MP4](results/pagoda-mtp2-ctx1/odp_iq2_s_step0-xhigh.mp4) |
| IQ2_S + NVFP4 (50) | low | finished | 64 | 111,006 | 70,134 | 63/63 | 3.08 | 7.12 | 7.82 | 18.33 | [Final](results/pagoda-mtp2-ctx1/odp_iq2_s_step50-low.png) / [MP4](results/pagoda-mtp2-ctx1/odp_iq2_s_step50-low.mp4) |
| IQ2_S + NVFP4 (50) | medium | finished | 39 | 78,193 | 56,024 | 38/38 | 2.13 | 5.37 | 4.31 | 12.01 | [Final](results/pagoda-mtp2-ctx1/odp_iq2_s_step50-medium.png) / [MP4](results/pagoda-mtp2-ctx1/odp_iq2_s_step50-medium.mp4) |
| IQ2_S + NVFP4 (50) | xhigh | finished | 47 | 88,771 | 97,968 | 46/46 | 2.21 | 9.61 | 5.45 | 17.43 | [Final](results/pagoda-mtp2-ctx1/odp_iq2_s_step50-xhigh.png) / [MP4](results/pagoda-mtp2-ctx1/odp_iq2_s_step50-xhigh.mp4) |
| IQ2_S + NVFP4 (100) | low | finished | 19 | 53,037 | 41,444 | 18/18 | 1.03 | 3.77 | 2.00 | 6.85 | [Final](results/pagoda-mtp2-ctx1/odp_iq2_s_step100-low.png) / [MP4](results/pagoda-mtp2-ctx1/odp_iq2_s_step100-low.mp4) |
| IQ2_S + NVFP4 (100) | medium | finished | 38 | 69,111 | 48,443 | 37/37 | 1.74 | 4.62 | 3.61 | 10.10 | [Final](results/pagoda-mtp2-ctx1/odp_iq2_s_step100-medium.png) / [MP4](results/pagoda-mtp2-ctx1/odp_iq2_s_step100-medium.mp4) |
| IQ2_S + NVFP4 (100) | xhigh | finished | 26 | 78,734 | 134,982 | 25/25 | 1.47 | 12.86 | 1.73 | 16.15 | [Final](results/pagoda-mtp2-ctx1/odp_iq2_s_step100-xhigh.png) / [MP4](results/pagoda-mtp2-ctx1/odp_iq2_s_step100-xhigh.mp4) |
| IQ2_S + NVFP4 (150) | low | finished | 15 | 44,300 | 34,231 | 14/14 | 0.81 | 3.19 | 1.42 | 5.46 | [Final](results/pagoda-mtp2-ctx1/odp_iq2_s_step150-low.png) / [MP4](results/pagoda-mtp2-ctx1/odp_iq2_s_step150-low.mp4) |
| IQ2_S + NVFP4 (150) | medium | finished | 22 | 48,620 | 34,554 | 21/21 | 1.20 | 3.25 | 1.10 | 5.63 | [Final](results/pagoda-mtp2-ctx1/odp_iq2_s_step150-medium.png) / [MP4](results/pagoda-mtp2-ctx1/odp_iq2_s_step150-medium.mp4) |
| IQ2_S + NVFP4 (150) | xhigh | finished | 53 | 113,403 | 182,093 | 52/52 | 2.51 | 17.94 | 5.21 | 25.85 | [Final](results/pagoda-mtp2-ctx1/odp_iq2_s_step150-xhigh.png) / [MP4](results/pagoda-mtp2-ctx1/odp_iq2_s_step150-xhigh.mp4) |
| IQ2_S + NVFP4 (200) | low | finished | 19 | 49,773 | 37,787 | 18/18 | 1.34 | 3.49 | 8.39 | 13.36 | [Final](results/pagoda-mtp2-ctx1/odp_iq2_s-low.png) / [MP4](results/pagoda-mtp2-ctx1/odp_iq2_s-low.mp4) |
| IQ2_S + NVFP4 (200) | medium | finished | 23 | 45,286 | 33,400 | 22/22 | 1.08 | 3.10 | 1.67 | 5.90 | [Final](results/pagoda-mtp2-ctx1/odp_iq2_s-medium.png) / [MP4](results/pagoda-mtp2-ctx1/odp_iq2_s-medium.mp4) |
| IQ2_S + NVFP4 (200) | xhigh | finished | 43 | 99,585 | 79,544 | 42/42 | 2.11 | 8.09 | 2.72 | 13.11 | [Final](results/pagoda-mtp2-ctx1/odp_iq2_s-xhigh.png) / [MP4](results/pagoda-mtp2-ctx1/odp_iq2_s-xhigh.mp4) |
| IQ3_XXS | low | finished | 24 | 47,397 | 32,270 | 23/23 | 0.19 | 3.05 | 2.60 | 5.95 | [Final](results/pagoda-mtp2-ctx1/iq3_xxs-low.png) / [MP4](results/pagoda-mtp2-ctx1/iq3_xxs-low.mp4) |
| IQ3_XXS | medium | finished | 11 | 28,277 | 19,850 | 10/10 | 0.09 | 1.92 | 4.86 | 6.91 | [Final](results/pagoda-mtp2-ctx1/iq3_xxs-medium.png) / [MP4](results/pagoda-mtp2-ctx1/iq3_xxs-medium.mp4) |
| IQ3_XXS | xhigh | finished | 48 | 92,454 | 101,394 | 47/47 | 0.41 | 10.37 | 4.10 | 15.11 | [Final](results/pagoda-mtp2-ctx1/iq3_xxs-xhigh.png) / [MP4](results/pagoda-mtp2-ctx1/iq3_xxs-xhigh.mp4) |
| IQ3_XXS + NVFP4 (0) | low | finished | 24 | 56,560 | 81,433 | 23/23 | 1.39 | 7.76 | 3.98 | 13.23 | [Final](results/pagoda-mtp2-ctx1/odp_iq3_xxs_step0-low.png) / [MP4](results/pagoda-mtp2-ctx1/odp_iq3_xxs_step0-low.mp4) |
| IQ3_XXS + NVFP4 (0) | medium | finished | 27 | 54,752 | 73,819 | 26/26 | 1.39 | 7.22 | 7.41 | 16.18 | [Final](results/pagoda-mtp2-ctx1/odp_iq3_xxs_step0-medium.png) / [MP4](results/pagoda-mtp2-ctx1/odp_iq3_xxs_step0-medium.mp4) |
| IQ3_XXS + NVFP4 (0) | xhigh | finished | 42 | 76,868 | 153,028 | 41/41 | 2.24 | 15.16 | 8.91 | 26.60 | [Final](results/pagoda-mtp2-ctx1/odp_iq3_xxs_step0-xhigh.png) / [MP4](results/pagoda-mtp2-ctx1/odp_iq3_xxs_step0-xhigh.mp4) |
| IQ3_XXS + NVFP4 (50) | low | finished | 52 | 113,138 | 150,798 | 51/51 | 2.84 | 15.28 | 10.70 | 29.16 | [Final](results/pagoda-mtp2-ctx1/odp_iq3_xxs_step50-low.png) / [MP4](results/pagoda-mtp2-ctx1/odp_iq3_xxs_step50-low.mp4) |
| IQ3_XXS + NVFP4 (50) | medium | finished | 18 | 49,903 | 38,717 | 17/17 | 1.09 | 3.72 | 2.97 | 7.84 | [Final](results/pagoda-mtp2-ctx1/odp_iq3_xxs_step50-medium.png) / [MP4](results/pagoda-mtp2-ctx1/odp_iq3_xxs_step50-medium.mp4) |
| IQ3_XXS + NVFP4 (50) | xhigh | finished | 73 | 122,054 | 133,993 | 72/72 | 2.85 | 13.93 | 5.95 | 22.93 | [Final](results/pagoda-mtp2-ctx1/odp_iq3_xxs_step50-xhigh.png) / [MP4](results/pagoda-mtp2-ctx1/odp_iq3_xxs_step50-xhigh.mp4) |
| IQ3_XXS + NVFP4 (100) | low | finished | 35 | 60,510 | 142,571 | 34/34 | 1.81 | 13.77 | 8.67 | 24.44 | [Final](results/pagoda-mtp2-ctx1/odp_iq3_xxs_step100-low.png) / [MP4](results/pagoda-mtp2-ctx1/odp_iq3_xxs_step100-low.mp4) |
| IQ3_XXS + NVFP4 (100) | medium | finished | 24 | 58,473 | 44,259 | 23/23 | 1.44 | 4.24 | 4.47 | 10.27 | [Final](results/pagoda-mtp2-ctx1/odp_iq3_xxs_step100-medium.png) / [MP4](results/pagoda-mtp2-ctx1/odp_iq3_xxs_step100-medium.mp4) |
| IQ3_XXS + NVFP4 (100) | xhigh | finished | 28 | 70,900 | 131,109 | 27/27 | 1.56 | 12.87 | 9.12 | 23.65 | [Final](results/pagoda-mtp2-ctx1/odp_iq3_xxs_step100-xhigh.png) / [MP4](results/pagoda-mtp2-ctx1/odp_iq3_xxs_step100-xhigh.mp4) |
| IQ3_XXS + NVFP4 (150) | low | budget exhausted | 63 | 131,292 | 140,493 | 62/62 | 2.87 | 14.83 | 1.63 | 19.87 | [Final](results/pagoda-mtp2-ctx1/odp_iq3_xxs_step150-low.png) / [MP4](results/pagoda-mtp2-ctx1/odp_iq3_xxs_step150-low.mp4) |
| IQ3_XXS + NVFP4 (150) | medium | finished | 38 | 66,000 | 49,891 | 37/37 | 1.69 | 4.95 | 0.43 | 7.22 | [Final](results/pagoda-mtp2-ctx1/odp_iq3_xxs_step150-medium.png) / [MP4](results/pagoda-mtp2-ctx1/odp_iq3_xxs_step150-medium.mp4) |
| IQ3_XXS + NVFP4 (150) | xhigh | finished | 51 | 129,643 | 144,985 | 50/50 | 2.61 | 15.21 | 9.55 | 27.68 | [Final](results/pagoda-mtp2-ctx1/odp_iq3_xxs_step150-xhigh.png) / [MP4](results/pagoda-mtp2-ctx1/odp_iq3_xxs_step150-xhigh.mp4) |
| IQ3_XXS + NVFP4 (200) | low | finished | 10 | 46,086 | 38,439 | 9/9 | 0.70 | 3.64 | 1.57 | 5.95 | [Final](results/pagoda-mtp2-ctx1/odp_iq3_xxs-low.png) / [MP4](results/pagoda-mtp2-ctx1/odp_iq3_xxs-low.mp4) |
| IQ3_XXS + NVFP4 (200) | medium | finished | 45 | 50,858 | 31,085 | 44/44 | 1.97 | 2.97 | 2.21 | 7.30 | [Final](results/pagoda-mtp2-ctx1/odp_iq3_xxs-medium.png) / [MP4](results/pagoda-mtp2-ctx1/odp_iq3_xxs-medium.mp4) |
| IQ3_XXS + NVFP4 (200) | xhigh | finished | 47 | 93,244 | 98,560 | 46/46 | 2.09 | 9.83 | 4.83 | 16.94 | [Final](results/pagoda-mtp2-ctx1/odp_iq3_xxs-xhigh.png) / [MP4](results/pagoda-mtp2-ctx1/odp_iq3_xxs-xhigh.mp4) |
| IQ3_S | low | finished | 19 | 67,270 | 56,716 | 18/18 | 0.28 | 5.97 | 3.88 | 10.20 | [Final](results/pagoda-mtp2-ctx1/iq3_s-low.png) / [MP4](results/pagoda-mtp2-ctx1/iq3_s-low.mp4) |
| IQ3_S | medium | finished | 14 | 26,347 | 16,676 | 13/13 | 0.10 | 1.67 | 2.85 | 4.67 | [Final](results/pagoda-mtp2-ctx1/iq3_s-medium.png) / [MP4](results/pagoda-mtp2-ctx1/iq3_s-medium.mp4) |
| IQ3_S | xhigh | finished | 24 | 76,430 | 64,946 | 23/23 | 0.32 | 6.88 | 5.39 | 12.71 | [Final](results/pagoda-mtp2-ctx1/iq3_s-xhigh.png) / [MP4](results/pagoda-mtp2-ctx1/iq3_s-xhigh.mp4) |
| IQ3_S + NVFP4 (0) | low | finished | 35 | 79,984 | 194,205 | 34/34 | 2.15 | 20.11 | 15.75 | 38.23 | [Final](results/pagoda-mtp2-ctx1/odp_iq3_s_step0-low.png) / [MP4](results/pagoda-mtp2-ctx1/odp_iq3_s_step0-low.mp4) |
| IQ3_S + NVFP4 (0) | medium | finished | 25 | 67,068 | 154,016 | 24/24 | 1.34 | 16.00 | 3.55 | 21.00 | [Final](results/pagoda-mtp2-ctx1/odp_iq3_s_step0-medium.png) / [MP4](results/pagoda-mtp2-ctx1/odp_iq3_s_step0-medium.mp4) |
| IQ3_S + NVFP4 (0) | xhigh | finished | 29 | 117,422 | 231,903 | 28/28 | 1.76 | 25.04 | 2.06 | 29.00 | [Final](results/pagoda-mtp2-ctx1/odp_iq3_s_step0-xhigh.png) / [MP4](results/pagoda-mtp2-ctx1/odp_iq3_s_step0-xhigh.mp4) |
| IQ3_S + NVFP4 (50) | low | finished | 67 | 113,745 | 414,573 | 66/66 | 3.17 | 43.50 | 9.91 | 56.88 | [Final](results/pagoda-mtp2-ctx1/odp_iq3_s_step50-low.png) / [MP4](results/pagoda-mtp2-ctx1/odp_iq3_s_step50-low.mp4) |
| IQ3_S + NVFP4 (50) | medium | finished | 37 | 80,842 | 201,079 | 36/36 | 1.78 | 20.88 | 2.72 | 25.52 | [Final](results/pagoda-mtp2-ctx1/odp_iq3_s_step50-medium.png) / [MP4](results/pagoda-mtp2-ctx1/odp_iq3_s_step50-medium.mp4) |
| IQ3_S + NVFP4 (50) | xhigh | finished | 44 | 130,680 | 281,610 | 43/43 | 1.98 | 30.20 | 1.61 | 33.87 | [Final](results/pagoda-mtp2-ctx1/odp_iq3_s_step50-xhigh.png) / [MP4](results/pagoda-mtp2-ctx1/odp_iq3_s_step50-xhigh.mp4) |
| IQ3_S + NVFP4 (100) | low | finished | 22 | 57,389 | 78,853 | 21/21 | 1.19 | 8.05 | 8.76 | 18.10 | [Final](results/pagoda-mtp2-ctx1/odp_iq3_s_step100-low.png) / [MP4](results/pagoda-mtp2-ctx1/odp_iq3_s_step100-low.mp4) |
| IQ3_S + NVFP4 (100) | medium | finished | 16 | 43,639 | 34,843 | 15/15 | 0.90 | 3.48 | 3.08 | 7.51 | [Final](results/pagoda-mtp2-ctx1/odp_iq3_s_step100-medium.png) / [MP4](results/pagoda-mtp2-ctx1/odp_iq3_s_step100-medium.mp4) |
| IQ3_S + NVFP4 (100) | xhigh | finished | 32 | 73,079 | 193,400 | 31/31 | 1.72 | 20.14 | 5.50 | 27.51 | [Final](results/pagoda-mtp2-ctx1/odp_iq3_s_step100-xhigh.png) / [MP4](results/pagoda-mtp2-ctx1/odp_iq3_s_step100-xhigh.mp4) |
| IQ3_S + NVFP4 (150) | low | finished | 38 | 81,954 | 58,477 | 37/37 | 1.97 | 6.19 | 5.39 | 13.79 | [Final](results/pagoda-mtp2-ctx1/odp_iq3_s_step150-low.png) / [MP4](results/pagoda-mtp2-ctx1/odp_iq3_s_step150-low.mp4) |
| IQ3_S + NVFP4 (150) | medium | finished | 15 | 51,487 | 40,694 | 14/14 | 1.09 | 4.20 | 5.72 | 11.07 | [Final](results/pagoda-mtp2-ctx1/odp_iq3_s_step150-medium.png) / [MP4](results/pagoda-mtp2-ctx1/odp_iq3_s_step150-medium.mp4) |
| IQ3_S + NVFP4 (150) | xhigh | finished | 29 | 69,496 | 188,913 | 28/28 | 1.32 | 19.70 | 2.51 | 23.60 | [Final](results/pagoda-mtp2-ctx1/odp_iq3_s_step150-xhigh.png) / [MP4](results/pagoda-mtp2-ctx1/odp_iq3_s_step150-xhigh.mp4) |
| IQ3_S + NVFP4 (200) | low | finished | 23 | 60,929 | 47,346 | 22/22 | 1.32 | 4.88 | 3.75 | 10.04 | [Final](results/pagoda-mtp2-ctx1/odp_iq3_s-low.png) / [MP4](results/pagoda-mtp2-ctx1/odp_iq3_s-low.mp4) |
| IQ3_S + NVFP4 (200) | medium | finished | 13 | 46,435 | 36,674 | 12/12 | 0.88 | 3.66 | 4.53 | 9.12 | [Final](results/pagoda-mtp2-ctx1/odp_iq3_s-medium.png) / [MP4](results/pagoda-mtp2-ctx1/odp_iq3_s-medium.mp4) |
| IQ3_S + NVFP4 (200) | xhigh | finished | 57 | 109,470 | 121,620 | 56/56 | 2.81 | 13.17 | 7.35 | 23.96 | [Final](results/pagoda-mtp2-ctx1/odp_iq3_s-xhigh.png) / [MP4](results/pagoda-mtp2-ctx1/odp_iq3_s-xhigh.mp4) |

Metrics for completed runs in CSV format  [summary](results/pagoda-mtp2-ctx1/summary.csv) | [turns](results/pagoda-mtp2-ctx1/turns.csv) | [pairs](results/pagoda-mtp2-ctx1/pairs.csv)

### Final browser captures

Each caption shows elapsed task time. The table links to the original 1280 by 720 captures and replays.

#### IQ2_XS

![IQ2_XS decoder and NVFP4 task times](results/pagoda-mtp2-ctx1/comparison-IQ2_XS.png)

#### IQ2_S

![IQ2_S decoder and NVFP4 task times](results/pagoda-mtp2-ctx1/comparison-IQ2_S.png)

#### IQ3_XXS

![IQ3_XXS decoder and NVFP4 task times](results/pagoda-mtp2-ctx1/comparison-IQ3_XXS.png)

#### IQ3_S

![IQ3_S decoder and NVFP4 task times](results/pagoda-mtp2-ctx1/comparison-IQ3_S.png)
<!-- pagoda:end -->

<!-- tb21:start -->
## Terminal-Bench 2.1 with vLLM and NIXL

The [eight-GPU comparison](evals/terminal2.1/#eight-gpu-terminal-bench-sweep) was cancelled before scoring. The pilot is excluded from results.
<!-- tb21:end -->

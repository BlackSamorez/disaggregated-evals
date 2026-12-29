# Pagoda on one RTX 5090

[Timings and final screenshots](../../README.md#pagoda-on-rtx-5090) | [Trial summary](summary.csv) | [Per-turn timings](turns.csv) | [IQ2_XS pairs](pairs.csv) | [Run configuration and hashes](queue.json)

The 12 trials ran sequentially in 2 hours 32 minutes from the first server launch to the last shutdown. All four arms received identical initial request bodies at each reasoning effort. All 438 follow-ups across 450 calls reused a prefix. Ten trials finished normally and two reached the context budget. All 12 have an actual browser capture and a replay.

| Decoder with MTP | Prefiller | Low min | Medium min | XHigh min |
|---|---|---:|---:|---:|
| IQ2_XS | Trained NVFP4 | 9.37 | 10.52 | 41.31 |
| IQ2_XS | None | 11.13 | 10.91 | 12.34 |
| IQ3_XXS | None | 5.95 | 6.91 | 15.11 |
| IQ3_S | None | 10.20 | 4.67 | 12.71 |

Both IQ3 variants completed all three runs with two review rounds and no final browser errors. IQ3_S medium had the lowest elapsed time, using 16,676 generated tokens and 2.85 minutes of tools. IQ3_XXS xhigh spent 3.21 minutes decoding a single reasoning-only reply omitted by Pi. See the [harness notes](../../evals/pagoda/#public-results) for how the counters handle these omissions.

## Cost of refreshing the prompt

With the trained NVFP4 prefiller, Qwen3.8-27B spent **0.56, 1.18 and 2.70 extra minutes** processing prompts across the low, medium and xhigh trajectories. Across all 112 ODP follow-ups, the server restored the previous prompt minus four tokens. It then processed those four tokens, the preceding reply as rendered by the template, and new inputs including screenshots. The decoder alone could also reuse tokens from its own replies.

The table shows ODP minus the same IQ2_XS decoder alone. Positive differences mean the paired run took longer or generated more tokens.

| Effort | Prefill min | Decode min | Tool min | Task min | Generated tokens |
|---|---:|---:|---:|---:|---:|
| Low | +0.56 | -4.37 | +2.23 | -1.76 | -37,383 |
| Medium | +1.18 | -2.01 | +0.53 | -0.39 | -18,620 |
| XHigh | +2.70 | +13.02 | +13.11 | +28.97 | +125,460 |

Each cell comes from one trajectory per configuration, using the same prompt and seed. The trajectories differ in output length, tools, images and final quality. These differences prevent attributing the wall-time ratios to weight transfers alone. Task time includes counting, network and client overhead. The CSV includes startup time and a separate end-to-end clock that covers setup and shutdown.

For the first request, each pair starts with an identical prompt. Follow-up requests differ. Time to first output measures the first nonempty reasoning, text or tool-call delta after submitting the generation request. It excludes pre-counting.

| Effort | First prompt tokens | First ODP s | First IQ2_XS s | Median follow-up ODP s | Median follow-up IQ2_XS s |
|---|---:|---:|---:|---:|---:|
| Low | 2,041 | 3.34 | 1.31 | 3.70 | 0.28 |
| Medium | 2,015 | 3.32 | 1.30 | 3.47 | 0.42 |
| XHigh | 2,053 | 3.31 | 1.30 | 2.01 | 0.37 |

## Interpreting the captures

The IQ2_XS low run reached the context limit before the mandatory reviews. Its final page had a JavaScript syntax error and showed only controls. ODP low and both IQ2_XS medium trials completed both reviews and displayed a scene.

ODP xhigh reached exactly 132,000 context tokens and generated 200,552 tokens cumulatively. Pi omitted five reasoning-only replies from the following requests. Their 99,654 output tokens cost 9.65 minutes of decoding. During the same run Chromium lost its page renderer. The software GPU worker was restarted at revisions 9, 10 and 11. The task clock ran throughout, including a 241-second capture failure. Chromium subsequently lacked WebGL and the page used its software fallback. The full 41.31 minutes include this disruption.

The harness retains the actual browser frames, including blank pages and errors. The MP4s compress gaps between frames. The screenshots support visual comparison without assigning an automated quality score.

## Reproduction

The [harness instructions](../../evals/pagoda/) describe installation, weights, flags and audit commands. The [inference harness](https://github.com/BlackSamorez/disaggregated-evals/tree/82ed1386f0d8fc77169e6c56255c4bbf4048f370/evals/pagoda) matches the hashed files used to launch the sweep. The CUDA build used llama.cpp fork revision `2659b4d8a` plus the multimodal changes committed locally in `09d739a4f`. The build preceded whitespace formatting. The manifest includes the original patch digest, executable and library hashes.

All runs used the same 32 GB GPU, one slot, all decoder layers on GPU, native MTP with two probabilistic drafts, the BF16 multimodal projector and one recurrent checkpoint. ODP used the trained refresh prefiller with RAM staging and the GPU buffer carve-out. Each trial had a 132,000-token full-context cap, a 32,768-token per-response limit and no trial wall timeout. Server and client timers overlap. Only completed responses contribute to token throughput.

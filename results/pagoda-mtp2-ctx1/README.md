# Pagoda on one RTX 5090

[Timings and final screenshots](../../README.md#pagoda-on-rtx-5090) | [Trial summary](summary.csv) | [Per-turn timings](turns.csv) | [Matched pairs](pairs.csv)

**72 of 72 trials recorded**. 66 finished with two reviews and 6 reached the context budget. Across 2,840 calls, 2,768 of 2,768 follow-ups reused a prefix. 72 trials have both a final browser capture and a replay.

Each entry measures one complete agent trajectory in minutes, excluding server startup. A dash means the result is pending. The [live table](../../README.md#pagoda-on-rtx-5090) separates prompt processing, generation and tool execution.

| Decoder with MTP | Prefiller | Low min | Medium min | XHigh min |
|---|---|---:|---:|---:|
| IQ2_XS | None | 11.13 | 10.91 | 12.34 |
| IQ2_XS | NVFP4 step 0 | 30.34 | 14.82 | 24.95 |
| IQ2_XS | NVFP4 step 50 | 14.43 | 37.49 | 48.98 |
| IQ2_XS | NVFP4 step 100 | 8.80 | 8.41 | 14.34 |
| IQ2_XS | NVFP4 step 150 | 6.36 | 18.00 | 29.61 |
| IQ2_XS | NVFP4 step 200 | 9.37 | 10.52 | 41.31 |
| IQ2_S | None | 8.77 | 3.20 | 20.30 |
| IQ2_S | NVFP4 step 0 | 29.17 | 30.49 | 21.62 |
| IQ2_S | NVFP4 step 50 | 18.33 | 12.01 | 17.43 |
| IQ2_S | NVFP4 step 100 | 6.85 | 10.10 | 16.15 |
| IQ2_S | NVFP4 step 150 | 5.46 | 5.63 | 25.85 |
| IQ2_S | NVFP4 step 200 | 13.36 | 5.90 | 13.11 |
| IQ3_XXS | None | 5.95 | 6.91 | 15.11 |
| IQ3_XXS | NVFP4 step 0 | 13.23 | 16.18 | 26.60 |
| IQ3_XXS | NVFP4 step 50 | 29.16 | 7.84 | 22.93 |
| IQ3_XXS | NVFP4 step 100 | 24.44 | 10.27 | 23.65 |
| IQ3_XXS | NVFP4 step 150 | 19.87 | 7.22 | 27.68 |
| IQ3_XXS | NVFP4 step 200 | 5.95 | 7.30 | 16.94 |
| IQ3_S | None | 10.20 | 4.67 | 12.71 |
| IQ3_S | NVFP4 step 0 | 38.23 | 21.00 | 29.00 |
| IQ3_S | NVFP4 step 50 | 56.88 | 25.52 | 33.87 |
| IQ3_S | NVFP4 step 100 | 18.10 | 7.51 | 27.51 |
| IQ3_S | NVFP4 step 150 | 13.79 | 11.07 | 23.60 |
| IQ3_S | NVFP4 step 200 | 10.04 | 9.12 | 23.96 |

## Cost of refreshing the prompt

The server restored the previous prompt minus four tokens on 2325 of 2325 ODP follow-ups. The prefiller then processed those four tokens, the preceding reply as rendered by the template, and new inputs including screenshots. The decoder alone could also reuse tokens from its own replies.

Step 0 uses each decoder's actual starting weights, including projections previously trained for IQ2_XXS. Steps 50, 100, 150 and 200 mark the four decoder-specific refresh rounds. The table subtracts the matching decoder-only run from the NVFP4 run at the same reasoning effort. Positive differences mean the paired run took longer or generated more tokens.

| Decoder | Step | Effort | Prefill min | Decode min | Tool min | Task min | Generated tokens |
|---|---:|---|---:|---:|---:|---:|---:|
| IQ2_XS | 0 | low | +3.14 | +2.45 | +12.52 | +19.21 | +28,353 |
| IQ2_XS | 0 | medium | +2.60 | +3.18 | -1.85 | +3.90 | +27,008 |
| IQ2_XS | 0 | xhigh | +3.97 | +7.58 | +0.65 | +12.61 | +73,620 |
| IQ2_XS | 50 | low | +1.50 | -3.18 | +5.08 | +3.30 | -24,369 |
| IQ2_XS | 50 | medium | +3.79 | +2.37 | +20.18 | +26.57 | +19,713 |
| IQ2_XS | 50 | xhigh | +3.36 | +9.41 | +23.37 | +36.64 | +97,483 |
| IQ2_XS | 100 | low | +0.66 | -5.69 | +2.87 | -2.33 | -51,423 |
| IQ2_XS | 100 | medium | +1.27 | -4.18 | +0.51 | -2.50 | -41,062 |
| IQ2_XS | 100 | xhigh | +1.23 | +2.23 | -1.47 | +2.00 | +23,588 |
| IQ2_XS | 150 | low | +0.37 | -5.14 | +0.21 | -4.77 | -45,733 |
| IQ2_XS | 150 | medium | +2.37 | +3.45 | +1.24 | +7.08 | +27,692 |
| IQ2_XS | 150 | xhigh | +2.79 | +5.93 | +8.33 | +17.27 | +55,361 |
| IQ2_XS | 200 | low | +0.56 | -4.37 | +2.23 | -1.76 | -37,383 |
| IQ2_XS | 200 | medium | +1.18 | -2.01 | +0.53 | -0.39 | -18,620 |
| IQ2_XS | 200 | xhigh | +2.70 | +13.02 | +13.11 | +28.97 | +125,460 |
| IQ2_S | 0 | low | +1.90 | +1.47 | +16.94 | +20.40 | +15,699 |
| IQ2_S | 0 | medium | +1.98 | +4.68 | +20.51 | +27.29 | +46,250 |
| IQ2_S | 0 | xhigh | +2.41 | +2.17 | -3.27 | +1.31 | +17,302 |
| IQ2_S | 50 | low | +2.90 | +4.25 | +2.22 | +9.56 | +39,887 |
| IQ2_S | 50 | medium | +2.05 | +3.02 | +3.58 | +8.80 | +30,176 |
| IQ2_S | 50 | xhigh | +1.49 | -4.51 | +0.17 | -2.87 | -40,196 |
| IQ2_S | 100 | low | +0.85 | +0.90 | -3.60 | -1.92 | +11,197 |
| IQ2_S | 100 | medium | +1.65 | +2.26 | +2.88 | +6.90 | +22,595 |
| IQ2_S | 100 | xhigh | +0.75 | -1.26 | -3.54 | -4.15 | -3,182 |
| IQ2_S | 150 | low | +0.63 | +0.33 | -4.18 | -3.31 | +3,984 |
| IQ2_S | 150 | medium | +1.11 | +0.90 | +0.38 | +2.42 | +8,706 |
| IQ2_S | 150 | xhigh | +1.79 | +3.82 | -0.07 | +5.54 | +43,929 |
| IQ2_S | 200 | low | +1.16 | +0.62 | +2.79 | +4.59 | +7,540 |
| IQ2_S | 200 | medium | +0.99 | +0.75 | +0.95 | +2.69 | +7,552 |
| IQ2_S | 200 | xhigh | +1.39 | -6.04 | -2.56 | -7.20 | -58,620 |
| IQ3_XXS | 0 | low | +1.19 | +4.71 | +1.38 | +7.28 | +49,163 |
| IQ3_XXS | 0 | medium | +1.30 | +5.31 | +2.55 | +9.27 | +53,969 |
| IQ3_XXS | 0 | xhigh | +1.83 | +4.79 | +4.82 | +11.49 | +51,634 |
| IQ3_XXS | 50 | low | +2.65 | +12.23 | +8.10 | +23.20 | +118,528 |
| IQ3_XXS | 50 | medium | +1.00 | +1.81 | -1.89 | +0.93 | +18,867 |
| IQ3_XXS | 50 | xhigh | +2.45 | +3.56 | +1.85 | +7.82 | +32,599 |
| IQ3_XXS | 100 | low | +1.62 | +10.72 | +6.07 | +18.49 | +110,301 |
| IQ3_XXS | 100 | medium | +1.35 | +2.33 | -0.39 | +3.36 | +24,409 |
| IQ3_XXS | 100 | xhigh | +1.16 | +2.50 | +5.03 | +8.55 | +29,715 |
| IQ3_XXS | 150 | low | +2.67 | +11.78 | -0.98 | +13.91 | +108,223 |
| IQ3_XXS | 150 | medium | +1.60 | +3.03 | -4.43 | +0.31 | +30,041 |
| IQ3_XXS | 150 | xhigh | +2.20 | +4.84 | +5.45 | +12.57 | +43,591 |
| IQ3_XXS | 200 | low | +0.51 | +0.59 | -1.03 | +0.00 | +6,169 |
| IQ3_XXS | 200 | medium | +1.88 | +1.05 | -2.65 | +0.38 | +11,235 |
| IQ3_XXS | 200 | xhigh | +1.68 | -0.54 | +0.73 | +1.83 | -2,834 |
| IQ3_S | 0 | low | +1.87 | +14.14 | +11.86 | +28.02 | +137,489 |
| IQ3_S | 0 | medium | +1.24 | +14.33 | +0.70 | +16.33 | +137,340 |
| IQ3_S | 0 | xhigh | +1.44 | +18.16 | -3.33 | +16.29 | +166,957 |
| IQ3_S | 50 | low | +2.89 | +37.53 | +6.03 | +46.68 | +357,857 |
| IQ3_S | 50 | medium | +1.68 | +19.21 | -0.13 | +20.85 | +184,403 |
| IQ3_S | 50 | xhigh | +1.67 | +23.32 | -3.78 | +21.16 | +216,664 |
| IQ3_S | 100 | low | +0.91 | +2.08 | +4.88 | +7.89 | +22,137 |
| IQ3_S | 100 | medium | +0.80 | +1.81 | +0.24 | +2.84 | +18,167 |
| IQ3_S | 100 | xhigh | +1.40 | +13.25 | +0.12 | +14.80 | +128,454 |
| IQ3_S | 150 | low | +1.69 | +0.22 | +1.50 | +3.59 | +1,761 |
| IQ3_S | 150 | medium | +0.99 | +2.53 | +2.88 | +6.41 | +24,018 |
| IQ3_S | 150 | xhigh | +1.00 | +12.81 | -2.87 | +10.89 | +123,967 |
| IQ3_S | 200 | low | +1.04 | -1.10 | -0.14 | -0.17 | -9,370 |
| IQ3_S | 200 | medium | +0.78 | +1.99 | +1.68 | +4.45 | +19,998 |
| IQ3_S | 200 | xhigh | +2.50 | +6.29 | +1.96 | +11.25 | +56,674 |

Trajectories differ in output length, tools, images and final quality. These differences prevent attributing the wall-time ratios to weight transfers alone. Task time includes counting, network and client overhead. The CSV includes startup time and a separate end-to-end clock that covers setup and shutdown.

For the first request, each pair starts with an identical prompt. Follow-up requests differ. Time to first output measures the first nonempty reasoning, text or tool-call delta after submitting the generation request. It excludes pre-counting.

| Decoder | Step | Effort | First prompt tokens | First control s | First ODP s | Median follow-up control s | Median follow-up ODP s |
|---|---:|---|---:|---:|---:|---:|---:|
| IQ2_XS | 0 | low | 2,041 | 1.31 | 3.34 | 0.28 | 3.26 |
| IQ2_XS | 0 | medium | 2,015 | 1.30 | 3.34 | 0.42 | 1.93 |
| IQ2_XS | 0 | xhigh | 2,053 | 1.30 | 3.32 | 0.37 | 2.08 |
| IQ2_XS | 50 | low | 2,041 | 1.31 | 3.46 | 0.28 | 2.24 |
| IQ2_XS | 50 | medium | 2,015 | 1.30 | 3.52 | 0.42 | 2.36 |
| IQ2_XS | 50 | xhigh | 2,053 | 1.30 | 3.36 | 0.37 | 2.56 |
| IQ2_XS | 100 | low | 2,041 | 1.31 | 3.33 | 0.28 | 4.45 |
| IQ2_XS | 100 | medium | 2,015 | 1.30 | 3.32 | 0.42 | 2.15 |
| IQ2_XS | 100 | xhigh | 2,053 | 1.30 | 3.33 | 0.37 | 2.04 |
| IQ2_XS | 150 | low | 2,041 | 1.31 | 3.34 | 0.28 | 2.16 |
| IQ2_XS | 150 | medium | 2,015 | 1.30 | 3.33 | 0.42 | 2.71 |
| IQ2_XS | 150 | xhigh | 2,053 | 1.30 | 3.33 | 0.37 | 3.73 |
| IQ2_XS | 200 | low | 2,041 | 1.31 | 3.34 | 0.28 | 3.70 |
| IQ2_XS | 200 | medium | 2,015 | 1.30 | 3.32 | 0.42 | 3.47 |
| IQ2_XS | 200 | xhigh | 2,053 | 1.30 | 3.31 | 0.37 | 2.01 |
| IQ2_S | 0 | low | 2,041 | 1.36 | 3.35 | 0.35 | 3.49 |
| IQ2_S | 0 | medium | 2,015 | 1.32 | 3.34 | 0.62 | 2.88 |
| IQ2_S | 0 | xhigh | 2,053 | 1.31 | 3.31 | 0.27 | 1.91 |
| IQ2_S | 50 | low | 2,041 | 1.36 | 3.34 | 0.35 | 2.31 |
| IQ2_S | 50 | medium | 2,015 | 1.32 | 3.30 | 0.62 | 3.89 |
| IQ2_S | 50 | xhigh | 2,053 | 1.31 | 3.35 | 0.27 | 2.06 |
| IQ2_S | 100 | low | 2,041 | 1.36 | 3.68 | 0.35 | 2.78 |
| IQ2_S | 100 | medium | 2,015 | 1.32 | 3.32 | 0.62 | 1.97 |
| IQ2_S | 100 | xhigh | 2,053 | 1.31 | 3.30 | 0.27 | 4.41 |
| IQ2_S | 150 | low | 2,041 | 1.36 | 3.34 | 0.35 | 3.44 |
| IQ2_S | 150 | medium | 2,015 | 1.32 | 3.31 | 0.62 | 4.34 |
| IQ2_S | 150 | xhigh | 2,053 | 1.31 | 3.33 | 0.27 | 2.08 |
| IQ2_S | 200 | low | 2,041 | 1.36 | 3.36 | 0.35 | 4.54 |
| IQ2_S | 200 | medium | 2,015 | 1.32 | 3.33 | 0.62 | 1.99 |
| IQ2_S | 200 | xhigh | 2,053 | 1.31 | 3.33 | 0.27 | 2.29 |
| IQ3_XXS | 0 | low | 2,041 | 1.30 | 3.32 | 0.59 | 3.83 |
| IQ3_XXS | 0 | medium | 2,015 | 1.32 | 3.30 | 0.62 | 2.34 |
| IQ3_XXS | 0 | xhigh | 2,053 | 1.31 | 3.30 | 0.36 | 3.28 |
| IQ3_XXS | 50 | low | 2,041 | 1.30 | 3.35 | 0.59 | 3.52 |
| IQ3_XXS | 50 | medium | 2,015 | 1.32 | 3.38 | 0.62 | 4.46 |
| IQ3_XXS | 50 | xhigh | 2,053 | 1.31 | 3.39 | 0.36 | 1.92 |
| IQ3_XXS | 100 | low | 2,041 | 1.30 | 3.33 | 0.59 | 2.37 |
| IQ3_XXS | 100 | medium | 2,015 | 1.32 | 3.35 | 0.62 | 4.43 |
| IQ3_XXS | 100 | xhigh | 2,053 | 1.31 | 3.35 | 0.36 | 2.53 |
| IQ3_XXS | 150 | low | 2,041 | 1.30 | 3.36 | 0.59 | 2.25 |
| IQ3_XXS | 150 | medium | 2,015 | 1.32 | 3.35 | 0.62 | 1.89 |
| IQ3_XXS | 150 | xhigh | 2,053 | 1.31 | 3.33 | 0.36 | 2.92 |
| IQ3_XXS | 200 | low | 2,041 | 1.30 | 3.39 | 0.59 | 4.51 |
| IQ3_XXS | 200 | medium | 2,015 | 1.32 | 3.34 | 0.62 | 1.98 |
| IQ3_XXS | 200 | xhigh | 2,053 | 1.31 | 3.41 | 0.36 | 2.08 |
| IQ3_S | 0 | low | 2,041 | 1.37 | 3.34 | 0.34 | 3.59 |
| IQ3_S | 0 | medium | 2,015 | 1.29 | 3.33 | 0.60 | 2.32 |
| IQ3_S | 0 | xhigh | 2,053 | 1.29 | 3.33 | 0.41 | 4.00 |
| IQ3_S | 50 | low | 2,041 | 1.37 | 3.34 | 0.34 | 2.21 |
| IQ3_S | 50 | medium | 2,015 | 1.29 | 3.36 | 0.60 | 2.20 |
| IQ3_S | 50 | xhigh | 2,053 | 1.29 | 3.36 | 0.41 | 1.91 |
| IQ3_S | 100 | low | 2,041 | 1.37 | 3.38 | 0.34 | 2.89 |
| IQ3_S | 100 | medium | 2,015 | 1.29 | 3.34 | 0.60 | 2.88 |
| IQ3_S | 100 | xhigh | 2,053 | 1.29 | 3.33 | 0.41 | 2.70 |
| IQ3_S | 150 | low | 2,041 | 1.37 | 3.34 | 0.34 | 3.17 |
| IQ3_S | 150 | medium | 2,015 | 1.29 | 3.35 | 0.60 | 4.50 |
| IQ3_S | 150 | xhigh | 2,053 | 1.29 | 3.35 | 0.41 | 1.91 |
| IQ3_S | 200 | low | 2,041 | 1.37 | 3.38 | 0.34 | 3.77 |
| IQ3_S | 200 | medium | 2,015 | 1.29 | 3.39 | 0.60 | 4.56 |
| IQ3_S | 200 | xhigh | 2,053 | 1.29 | 3.35 | 0.41 | 2.57 |

## Run configurations and hashes

[Original 12 trials](queue.json) | [IQ2_S control](queue-iq2_s.json) | [IQ2_XS + NVFP4 (0)](queue-odp_step0.json) | [IQ2_XS + NVFP4 (50)](queue-odp_step50.json) | [IQ2_XS + NVFP4 (100)](queue-odp_step100.json) | [IQ2_XS + NVFP4 (150)](queue-odp_step150.json) | [IQ2_S + NVFP4 (0)](queue-odp_iq2_s_step0.json) | [IQ2_S + NVFP4 (50)](queue-odp_iq2_s_step50.json) | [IQ2_S + NVFP4 (100)](queue-odp_iq2_s_step100.json) | [IQ2_S + NVFP4 (150)](queue-odp_iq2_s_step150.json) | [IQ2_S + NVFP4 (200)](queue-odp_iq2_s.json) | [IQ3_XXS + NVFP4 (0)](queue-odp_iq3_xxs_step0.json) | [IQ3_XXS + NVFP4 (50)](queue-odp_iq3_xxs_step50.json) | [IQ3_XXS + NVFP4 (100)](queue-odp_iq3_xxs_step100.json) | [IQ3_XXS + NVFP4 (150)](queue-odp_iq3_xxs_step150.json) | [IQ3_XXS + NVFP4 (200)](queue-odp_iq3_xxs.json) | [IQ3_S + NVFP4 (0)](queue-odp_iq3_s_step0.json) | [IQ3_S + NVFP4 (50)](queue-odp_iq3_s_step50.json) | [IQ3_S + NVFP4 (100)](queue-odp_iq3_s_step100.json) | [IQ3_S + NVFP4 (150)](queue-odp_iq3_s_step150.json) | [IQ3_S + NVFP4 (200)](queue-odp_iq3_s.json)

## Interpreting the captures

The IQ2_XS low run reached the context limit before the mandatory reviews. Its final page had a JavaScript syntax error and showed only controls. IQ2_XS with ODP at low effort and both IQ2_XS medium trials completed both reviews and displayed a scene.

During IQ2_XS with the step-zero prefiller at low effort, Chromium lost its page renderer twice. The SwiftShader worker was restarted 295 seconds after revision 6 began and 104 seconds after revision 7 began. The clock kept running and both delays count toward tool and total time. The agent received no edits or hints.

IQ2_XS with ODP at xhigh reached exactly 132,000 context tokens and generated 200,552 tokens cumulatively. Pi omitted five reasoning-only replies from the following requests. Their 99,654 output tokens cost 9.65 minutes of decoding. During the same run Chromium lost its page renderer. The software GPU worker was restarted at revisions 9, 10 and 11. The task clock ran throughout, including a 241-second capture failure. Chromium subsequently lacked WebGL and the page used its software fallback. The full 41.31 minutes include this disruption.

The IQ2_S xhigh control needed five manual interrupts of infinite loops in generated Python and JavaScript scanners. On a newline, the scanner increased the line number and continued without advancing the input cursor. Only the stuck subprocesses received SIGINT. The task clock ran uninterrupted, including 268 seconds in those tools. Treat the xhigh timing as an assisted run. Without interruption the first loop would never have returned. No code fixes or hints were given to the model. The context limit ended the run before the review rounds. The final image shows controls over a mostly empty blue scene.

Both IQ3 controls finished with two reviews and no final browser errors at all three efforts. IQ3_XXS xhigh spent 3.21 minutes decoding a single reasoning-only reply omitted by Pi. See the [harness notes](../../evals/pagoda/#public-results) for how the counters handle these omissions.

The harness retains the actual browser frames, including blank pages and errors. The MP4s compress gaps between frames. The screenshots support visual comparison without assigning an automated quality score.

## Reproduction

The [harness instructions](../../evals/pagoda/) describe installation, weights, flags and audit commands. The [inference harness](https://github.com/BlackSamorez/disaggregated-evals/tree/82ed1386f0d8fc77169e6c56255c4bbf4048f370/evals/pagoda) matches the original 12 trials. The added [IQ2_S control](https://github.com/BlackSamorez/disaggregated-evals/tree/060a962/evals/pagoda) and [matched NVFP4 queues](https://github.com/BlackSamorez/disaggregated-evals/tree/233779a474d1ed059a7bd261fa05476b31013eb4/evals/pagoda) use updated launchers. All queues use the same CUDA build, template, agent, sampling, initial prompts and budget. The CUDA build used llama.cpp fork revision `2659b4d8a` plus the multimodal changes committed locally in `09d739a4f`. The build preceded whitespace formatting. The manifest includes the original patch digest, executable and library hashes.

All runs used the same 32 GB GPU, one slot, all decoder layers on GPU, native MTP with two probabilistic drafts, the BF16 multimodal projector and one recurrent checkpoint. ODP used the trained refresh prefiller with RAM staging and the GPU buffer carve-out. Each trial had a 132,000-token full-context cap, a 32,768-token per-response limit and no trial wall timeout. Server and client timers overlap. Only completed responses contribute to token throughput.

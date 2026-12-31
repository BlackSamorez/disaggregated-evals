# Local RAM prefiller measurements

This directory contains the local experiment scripts and results for `odp-ram-only`. They are kept outside the llama.cpp commits.

## RTX 5090 with IQ2_XXS

The trained NVFP4 prefiller first beat the decoder alone at 4096 tokens among the lengths tested. At 8192 it reduced median TTFT by 42.3%, and at 16384 by 39.2%. At 512 tokens it added 713 ms. Q4_K_M and Q6_K were slower than the decoder alone at every measured length.

| Prompt tokens | Decoder (ms) | NVFP4 carve-out (ms) | NVFP4 dedicated (ms) | Q4_K_M carve-out (ms) | Q6_K carve-out (ms) |
|---:|---:|---:|---:|---:|---:|
| 512 | 109.98 | 822.96 | 801.29 | 845.33 | 1105.86 |
| 1024 | 216.12 | 824.35 | 804.57 | 844.63 | 1113.35 |
| 2048 | 428.23 | 831.59 | 811.06 | 852.08 | 1113.28 |
| 4096 | 888.29 | 851.47 | 830.81 | 932.03 | 1138.64 |
| 8192 | 1895.00 | 1094.18 | 1073.09 | 1919.06 | 2221.50 |
| 16384 | 3879.52 | 2359.61 | 2304.10 | 4014.78 | 4619.54 |

The [TTFT medians](ttft-5090-iq2.csv) use the same methodology as the IQ1_S measurements below. Each measurement starts with an uncached prompt, with checkpoints disabled in all five modes. At 8192 tokens the carve-out saved 412.5 MiB of VRAM and added 21 ms compared with dedicated buffers. The [raw observations](ttft-5090-iq2/) include warmups.

The [generation test](ttft-5090-iq2/generation.csv) used 512 uncached prompt tokens, greedy sampling, 128 generated tokens with EOS ignored and a single slot. The reported rate is the median of three server-side generation rates after one warmup, excluding prompt processing.

| Decoder | Prefiller | Generated tokens/s |
|---|---|---:|
| IQ1_S | None | 147.66 |
| IQ2_XXS | None | 137.90 |
| IQ2_XXS | Trained NVFP4, carve-out | 138.99 |

IQ2_XXS decoded 6.6% slower than IQ1_S. The two IQ2_XXS configurations differed by 0.8%. They produced the same 128 tokens on this synthetic prompt. The rate measures 127 decode steps because prompt processing supplies the first token. Task quality requires a separate evaluation.

![Median TTFT with IQ2_XXS on RTX 5090](ttft-5090-iq2.png)

## Verification of the reviewed build

- On `23fb85de0`, 24 main tests, 166 CPU architecture cases, 10 targeted CUDA architecture cases and 693 selected CUDA matrix operation checks passed. The scheduler and argument parser tests also passed.
- The CUDA comparison used 160 synthetic GGUF fixtures, each with a decoder-only baseline, the same weights as a RAM prefiller, and the same weights with the carve-out. Nine fixtures ran with flash attention off. All decoder weights were byte-identical after each call. The largest absolute logit difference was 0.00000129 on the looped Inkling-2 fixture. This checks execution and restoration with equivalent weights. A separately trained prefiller can change quality.
- With a deliberately impossible fit target, both configurations logged warnings and served completions. A mismatched Llama and Qwen pair returned exit code 1 from `llama-fit-params --fit-print on`.
- The two-turn server checks exercised `draft-simple`, `draft-mtp` and the five n-gram modes. The synthetic MTP fixture proposed tokens but had zero acceptances. On Qwen3.5-0.8B, draft-simple changed some greedy tokens relative to standard decoding. The same change occurred in the decoder-only control. With drafting fixed on or off, the self-paired output matched the corresponding unpaired control.
- The Harbor checks validated the task assignment and sent only two synthetic chat turns per configuration. The separate IQ2_XXS comparison below uses scored trials.

## Terminal-Bench 2.1 connector

The IQ2_XXS run uses 78 tasks per mode, one attempt per task, and seven B200s. The same task runs on the same GPU in each mode. Each GPU serves one configuration at a time with a single active trial. The order alternates across GPUs. The comparison covers this subset only. The run plan in `~/odp-tb21-iq2/plan.json` records the actual task names, GPU assignments and commands.

```sh
watch -n 10 cat ~/odp-tb21-iq2/progress.txt
python3 evals/terminal2.1/report.py ~/odp-tb21-iq2
```

The historical `tb21-iq2` tmux session hosted the evaluation. A separate reporter refreshed `progress.txt` and `report.txt` every 45 seconds until the launcher exits. The latter file includes per-task exceptions, unmatched tasks and paired wins and losses. While jobs are running, missing trials include work in progress. The previous IQ1_S run was interrupted and is separate in `~/odp-tb21`.

The model is Unsloth Qwen3.8-27B UD-IQ2_XXS from revision `4ca720788d1e01f1bff70c033e0d0028fd02e502`. The RAM arm adds the matching IQ2_XXS variant of the ISTA-DASLab NVFP4 prefiller from `b42f9b32657ff8221bbbd705d967a1cb7806bd12`. All 64 block files were checked against their LFS SHA-256 values before repacking. The final GGUF hashes are below.

| File | SHA-256 |
|---|---|
| Decoder | `e792d8fb3142fe6d9171876d6da0f71f05a71028718debc72dbec93ff645e67d` |
| Repacked prefiller | `ea59e4382e2d4f02fcb0cf16de669c45dc11f9ef11b9139a29e0cad498b3e0b3` |

Both configurations use one slot, a 131072-token context, a 32768-token output limit, 8192-token batches and microbatches, the same sampling settings, and xhigh reasoning effort. Stock Harbor Terminus-2 sends the conversation to the local OpenAI-compatible endpoint with summarization disabled. The RAM server uses the carve-out and `-ctxcp 0`. The decoder-only server retains the default 32 checkpoints. Both set `-cram 0`. Disabling checkpoints avoids extra prefill passes for snapshots but can require reprocessing the full history on subsequent turns. Scores reflect the combined model and cache settings.

The original `tasks.txt` lists 89 tasks. The measured subset in `tasks-refresh.txt` has 78. Specify the subset explicitly to reproduce the measurements.

The launcher uses the Harbor environment and cached dataset in `~/llm-refill/evals/terminal2.1`. Set `TERMINAL21_HOME` to change this path. Set `ODP_ASSETS` to a directory with `bin/llama-server`, `decoder.gguf` and `prefiller.gguf`. The following example validates the run plan without launching any trials.

```sh
ODP_ASSETS=/path/to/assets bash evals/terminal2.1/local.sh --task-list evals/terminal2.1/tasks-refresh.txt --ram-ctxcp 0 --dry-run --out /tmp/odp-plan-iq2
```

Use a new output directory for each run. By default the launcher uses visible GPUs with no compute processes and zero reported utilization at launch. It supports explicit placement with `--gpus 0,2` and independent processes with `--replicas 2`. Use `--mode decoder` or `--mode ram` for one configuration.

## Throughput on B200 with IQ1_S

[batching-b200.csv](batching-b200.csv) records a synthetic three-turn test on the initial RAM implementation at `4b7799119`. Each conversation starts with 2049 tokens, generates 256 tokens per turn and appends 200 more prompt tokens for each follow-up. The reported aggregate output rate includes prefill and local HTTP overhead. The test uses a 16384-token context per client and two repetitions. This measures serving throughput, not task scores.

Two independent RAM workers reached 79.62 output tokens/s per GPU. Four reached 82.34 while median conversation latency rose from 18.08 to 36.70 seconds. Queuing two clients on one slot lost all follow-up prefix reuse. The decoder-only server reached 96.11 tokens/s with one slot and 203.26 with four continuously batched slots. Those four slots do not match the RAM setup used for scoring.

### Multiple slots

The committed server accepts one slot with a prefiller. The shared context can process multiple sequences with one set of weights per call. Removing the guard alone allowed an incoming prompt to join an active generation batch, which reproduced an HTTP 500 on a staggered request.

An isolated prototype limited each rendered batch to consecutive rows in the same phase. It updated the prefiller prefix for every participating slot after a successful call and carried that boundary through prompt and state copies. Both the prototype and a version with continuous batching disabled served concurrent and staggered requests on the Qwen3.8-27B pair. With unified KV, the prototype also reused 508 tokens from a second slot on Qwen3.5-0.8B with draft-simple.

The [prototype measurements](prototype-b200.csv) used the same synthetic client workload and GPU as the independent RAM workers. The two sets of runs used different builds and only two repetitions. The two-slot throughput difference is smaller than the variation between runs. Four slots improved aggregate throughput by 24% over four independent workers. Both slot counts preserved 2045 and 2501 cached tokens on the follow-up turns.

| Clients | Server configuration | Output tokens/s | Median conversation (s) |
|---:|---|---:|---:|
| 2 | Two independent workers | 79.62 | 18.08 |
| 2 | One server, two slots | 80.44 | 19.09 |
| 4 | Four independent workers | 82.34 | 36.70 |
| 4 | One server, four slots | 102.38 | 29.99 |

## Time to first token on RTX 5090 with IQ1_S

The RTX 5090 run used the sources in `23fb85de0` with CUDA 13.1 and a Release build. The 25 files changed relative to `70138320c` were checked against the local tree by SHA-256. The decoder was Unsloth Qwen3.8-27B UD-IQ1_S. The prefillers were the repacked ISTA-DASLab NVFP4 prefiller and Unsloth UD-Q4_K_M and UD-Q6_K GGUFs. This test measures latency only.

[ttft.py](ttft.py) measures elapsed time from the local HTTP request to the first streamed event containing token IDs. It checks prompt length, zero cache reuse, complete trial counts and token agreement between both NVFP4 allocation modes. Timings exclude loading and the first request at each length. Prompts are slices of the same pretokenized text.

```sh
python3 evals/terminal2.1/ttft.py --server build/bin/llama-server \
    --decoder "$IQ1_S" --prefiller "$NVFP4" --q4 "$Q4_K_M" --q6 "$Q6_K" --out /tmp/odp-ttft
python3 evals/terminal2.1/ttft.py --out /tmp/odp-ttft --summarize
```

The default sweep covers 512 to 16384 prompt tokens in powers of two. It uses one slot, a 16896-token context, batch and microbatch size 8192, flash attention, greedy decoding, two generated tokens and no speculation or context checkpoints. Each point in [the CSV](ttft-5090.csv) is the median of five measurements after one warmup. The chart uses the carve-out for all three prefillers. The CSV also includes NVFP4 with dedicated VRAM.

The [raw results](ttft-5090/) include 150 timed requests and 30 warmups. At 512 tokens, the NVFP4 carve-out took 828 ms compared with 113 ms for the decoder alone. Its first win was at 4096 tokens. At 8192 tokens it reduced TTFT by 43.3% and at 16384 by 40.7%. The carve-out saved 412.5 MiB of VRAM and added 25 ms at 8192 tokens compared with dedicated buffers. Q4 was within 1.3% of the decoder at 8192 and 16384. Q6 was slower at all six lengths.

![Median TTFT on the RTX 5090](ttft-5090.png)

## Paused GSQ refresh experiment

The historical GSQ run's frozen binaries, checksums and pause metadata live under `.cache/iq2-refresh/terminal21` in the eval checkout. Trial files remain in `~/odp-tb21-gsq-iq2-xs-refresh`. The dry run verifies the original records and reconstructs outstanding jobs in temporary directories without starting inference.

```sh
~/llm-refill/evals/terminal2.1/.venv/bin/python evals/terminal2.1/resume.py
```

The optional `--resume` switch uses the verified, relocated binary. The original plan on disk stays intact. The historical comparison against the archived BF16 run is available through `compare_bf16.py`. For a new post-training evaluation, set `LLAMA_SERVER` to the server binary and pass the campaign directory to `after_training.py`. It expects a fresh results directory and the original refresh training export layout.

## GSQ-RCO refresh with vLLM and NIXL

The comparison uses the [78-task selection](tasks-refresh.txt) in both arms of each run, one attempt per task with stock Harbor Terminus-2. The four decoders are IQ2_XS, IQ2_S, IQ3_XXS and IQ3_S from [GSQ-RCO](https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF/tree/b00a77081c17303af762b6166ebfe0f07d0bfc90). Each comparison uses its own step-200 NVFP4 prefiller. The task list SHA-256 is `baafa5246810f9b596dd04030fb1518dc532d2bcc7bd8cb99fe7260a619c4472`. This is a subset of Terminal-Bench 2.1.

The control runs one GPU for all tokens. The pair runs a separate producer and consumer on two GPUs using vLLM's NixlConnector, following the [disaggregated serving example](https://github.com/IST-DASLab/disaggregated-quantization). Each decoder uses up to six concurrent trials in the sweep, eight server slots, 8,192 batched tokens and an 80 GiB KV budget per GPU. Both arms use a 131,072-token context and up to 32,768 generated tokens per call, xhigh thinking with preserved reasoning, temperature 1, top-p 0.95, top-k 20 and seed 20261024. Harbor task time limits remain active. Prefix caching, speculation and agent summarization are disabled. Wall times reflect different GPU counts and full-prompt recomputation.

### Numerical scope

- The decoder uses the 851-tensor BF16 text export of the exact GGUF used for training. The worker applies the llama.cpp CUDA Q8_1 row quantizer to the inputs of 256 fused linear modules (400 original projections) and the output head, then reconstructs BF16 activations for GEMM. Embedding lookup, norms and BF16 recurrent branches keep their original inputs.
- The prefiller expands the packed NVFP4 weights with their stored scales. It uses the refresh training code's ggml NVFP4 activation quantizer. It retains its trained norms. Both servers use the decoder tokenizer.
- This approximates the activation precision of the CUDA row path. BF16 GEMM, integer accumulation, affine block corrections and batched MMQ rounding can give different logits. For this hybrid model vLLM transfers the first N-1 prompt tokens and the decoder processes the last prompt token to sample token one. The llama.cpp Pagoda runs sample token one on the prefiller.
- Producer and consumer paths differ, so the connector's checkpoint-name compatibility check is disabled. The launcher checks the training receipts and file hashes, architecture, layer layout and projection schemes. The gateway requires a valid local producer handoff for N-1 tokens on every paired request. A missing transfer is an error. The runner checks actual consumer counters before and after the benchmark.

### Reproduce a comparison

Use the refresh checkout with its ggml quantizer and patched vLLM 0.31.0+refill.1, NIXL 1.5.0, CUDA 13, a matching llama.cpp checkout and three available B200s. The training checkout used for this experiment includes local changes on top of `02a2824919c21495bcb9b55914cf64e4a2812894`. Its packed model loader and GGUF importer are required. The Harbor environment needs the Terminal-Bench 2.1 task cache and Docker images. Run from this directory. The output directory must be new.

```bash
export REFILL=/path/to/refresh-checkout
export TERMINAL21_HOME=/path/to/harbor-terminal2.1
export HARBOR_PYTHON="$TERMINAL21_HOME/.venv/bin/python"
export GPUS=0,1,2
llama=/path/to/disaggregated-llama.cpp
stage=/path/to/refresh-run/3
decoder=/path/to/decoder-BF16-text
work=/path/to/private-runs
mkdir -p "$work"
bash "$REFILL/training/bin/build_ggml_quantizer.sh" "$llama"
bash build_q8_1.sh "$llama" "$work/q8_1.so"
"$REFILL/serving/.venv-vllm-dev/bin/python" -m unittest test_pd_gateway
"$HARBOR_PYTHON" run_vllm.py --dry-run --out "$work/check"
bash vllm_pair.sh "$decoder" "$stage" "$work/comparison" "$work/q8_1.so"
```

The three GPU indices are producer, consumer and control, in that order. Use the same BF16 directory as training. To prepare it before training, run the following in the refresh checkout.

```bash
training/.venv/bin/python training/bin/refill.py export-vllm --text-only \
    --gguf "$decoder_gguf" --base-model "$base_model" --output "$decoder"
```

The launcher binds ports 19750-19753 and NIXL side channels 19851-19852 on loopback. Set `GATEWAY_PORT` to move this range for a second comparison on three other GPUs. For example, 19760 reserves 19760-19763 and 19861-19862. It verifies Q8_1 rounding and runs two synthetic turns per arm before starting the scored jobs. `weights.json` identifies the models. `eval/plan.json` stores the preflight counters and task list. `eval/transfers.json` contains measured NIXL deltas. The private `requests.jsonl` includes the preflight, token counts, timings and failures. Harbor job directories also contain private prompts and transcripts. Keep all of these outside Git.

```bash
watch -n 30 "$HARBOR_PYTHON report.py $work/comparison/eval"
```

The report shows passes against the planned denominator, timeouts and unscored trials separately. The paired comparison includes only scored results with matching task checksums.

### Eight-GPU Terminal-Bench sweep

Each format gets two GPUs. In the control phase two independent decoders run [disjoint sets of 39 tasks](shards.json). This partition balances historical durations using no answer or reward data. The other phase runs all 78 tasks through one NIXL producer and one consumer. Two configurations start in each mode. Each GPU pair switches modes independently, so a long task delays only its own pair. Every task has one attempt per arm and decoder, for 624 trials.

The launcher first measures four, six and eight clients on IQ2_XS with synthetic prompts of about 3,600 tokens and 256 generated tokens. These requests are excluded from the scored run. It chooses the smallest batch attaining 90% of the best harmonic mean throughput across both routes, subject to the supplied concurrency ceiling. Each decoder uses the same limit. The sweep reserves headroom on the Docker volume by delaying new environment starts whenever free space on the root filesystem drops below the specified threshold. Existing agents keep running. This check occurs before setup and agent timers. Use a host where Docker stores its writable layers on the root filesystem.

Create a private JSON file with keys `IQ2_XS`, `IQ2_S`, `IQ3_XXS` and `IQ3_S`. Each value is an object containing `decoder` and `stage`, the absolute paths used by the single-comparison command. Use the same environment variables and compiled Q8_1 library as above.

```bash
export GPUS=0,1,2,3,4,5,6,7
"$HARBOR_PYTHON" -m unittest test_sweep_vllm
"$HARBOR_PYTHON" sweep_vllm.py --models "$work/models.json" --q8 "$work/q8_1.so" \
    --out "$work/sweep" --max-parallel 6 --reserve-gib 8
```

The probe writes `IQ2_XS/probe/eval/probe.json`. Each format has a `comparison.txt` after both phases finish. To inspect the two control shards and paired results once their plans exist, run the command below. Reusing the output directory skips completed jobs. The launcher stops on an incomplete directory so the operator can inspect the records before deciding how to resume.

```bash
"$HARBOR_PYTHON" report.py "$work/sweep/IQ3_S"/{decoder0,decoder1,nixl}/eval
```

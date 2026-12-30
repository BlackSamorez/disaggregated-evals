# Pagoda with llama.cpp

Use one RTX 5090, one server process, one slot and one agent at a time. This is a visual coding task. A running page, the final screenshot and the cost of the agent trajectory are separate observations. There is no automatic visual quality score.

The original prompt, Pi agent, browser history and dependency locks come from `llm-refill` revision `c37a1c3`, under `evals/pagoda`. The agent can read, write, edit, run bash and request real Chromium screenshots. It receives two mandatory screenshot review rounds after its initial attempt if the budget allows. A changed HTML file produces a new revision and up to six 1280x720 SwiftShader frames. Unchanged files reuse the last capture. The harness keeps browser errors and does not repair the HTML. The agent runs with a clean environment and Linux Landlock restrictions. The browser allows the local revision server and selected public library and font CDNs.

## Protocol

Each arm runs low, medium and xhigh reasoning using the official Qwen3.8 template with thinking preserved. Each group uses one MTP decoder alone and with five matching NVFP4 checkpoints. The unsuffixed NVFP4 arms below use the final 200-update export.

| Arm | Decoder | Prefiller |
|---|---|---|
| decoder | GSQ-RCO IQ2_XS with MTP | None |
| odp | GSQ-RCO IQ2_XS with MTP | IQ2_XS refresh |
| iq2_s | GSQ-RCO IQ2_S with MTP | None |
| odp_iq2_s | GSQ-RCO IQ2_S with MTP | IQ2_S refresh |
| iq3_xxs | GSQ-RCO IQ3_XXS with MTP | None |
| odp_iq3_xxs | GSQ-RCO IQ3_XXS with MTP | IQ3_XXS refresh |
| iq3_s | GSQ-RCO IQ3_S with MTP | None |
| odp_iq3_s | GSQ-RCO IQ3_S with MTP | IQ3_S refresh |

For the earlier checkpoints, append `_step0`, `_step50`, `_step100` or `_step150` to an NVFP4 arm. For example, `odp_iq2_s_step50` loads `Qwen3.8-27B-ODP-IQ2_S-step50.gguf`. Step zero is the exact warm start for that decoder. It combines projections previously trained for IQ2_XXS with the target decoder's norms and shared weights. Steps 50, 100 and 150 are the packed exports used for the next round of on-policy sampling. Each stage uses the same decoder, multimodal projector and agent settings.

Every arm uses the original BF16 multimodal projector, native speculative decoding with two probabilistically sampled draft tokens, seed 20261024, temperature 1, top_p 0.95, top_k 20, min_p 0, repeat penalty 1 and presence penalty 0. A two-turn synthetic image and coding probe compared lengths 1, 2 and 3. Length 2 gave the lowest combined decode time on both IQ2_XS arms. The MTP decoder adds 15 prediction-head tensors. Its 851 original tensors matched the training decoder byte for byte.

All arms use one slot, flash attention, prompt caching, no context shifting, `-cram 0` and `-b 8192 -ub 8192`. Each paired arm uses `--prefiller-carve-out`. All arms use `-ctxcp 1` to retain the latest recurrent checkpoint. On this server revision it normally sits four tokens before the end of the last prompt. The prefiller must rewind to the previous prompt boundary before refreshing the latest reply. Disabling checkpoints forces Qwen to recompute the full history on follow-up calls. This compares serving configurations. A full history refresh can cost several uploads per turn. Record the observed cache hits, processed tokens and generated lengths with any time difference. The default sweep checks that all decoder layers are on the GPU. BF16 is available separately via `--arms bf16` with automatic CPU/GPU placement. It does not fit entirely on the 32 GB card.

The hard limit is **132,000 full-context tokens per trial**. Before each call the gateway uses llama.cpp's `/v1/chat/completions/input_tokens` on the actual template, reasoning, tools and images. It limits generation to the lesser of 32,768 and the remaining space. Per-response truncation triggers a continuation with the same history. Each completed call is checked against server usage. Prompt totals are never added to previous prompt totals to set the budget. The server allocates 132,096 positions for alignment. The trial has no wall-time deadline, no compaction and no automatic restart. Browser operation timeouts surface as diagnostics for the agent.

## Setup

The run needs Linux with Landlock ABI 6 or newer, Python 3.12, uv, the CUDA-enabled llama.cpp ODP fork with multimodal support, and headless Chromium dependencies. Build from the selected checkout, in the commands below `$ROOT` points to this evaluation repository and `$LLAMA` to llama.cpp.

```sh
cmake -S "$LLAMA" -B "$ROOT/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120a-real -DLLAMA_BUILD_UI=OFF
cmake --build "$ROOT/build" --target llama-server -j 12
git -C "$LLAMA" rev-parse HEAD > "$ROOT/source.commit"
git -C "$LLAMA" diff --binary HEAD -- include src tools common > "$ROOT/multimodal.diff"
cd "$ROOT/evals/pagoda"
uv sync --frozen --no-dev
export PATH="$PWD/.venv/bin:$PATH"
npm ci --ignore-scripts --no-audit --no-fund
export PLAYWRIGHT_BROWSERS_PATH="$PWD/.cache/browsers"
python -m playwright install --only-shell chromium
python check.py
python -m unittest -q
```

The check uses scripted tool calls and real Chromium without a model. Run it before launching any trial in this checkout because both use the same agent workspace link.

Place the following files in `$ROOT/weights`. The launcher verifies SHA-256 values from `run.py` or the training export receipt before using each model.

- `Qwen3.8-27B-GSQ-RCO-IQ2_XS-mtp.gguf`, `Qwen3.8-27B-GSQ-RCO-IQ2_S-mtp.gguf`, `Qwen3.8-27B-GSQ-RCO-IQ3_XXS-mtp.gguf`, and `Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf` from [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF/tree/b00a77081c17303af762b6166ebfe0f07d0bfc90).
- `Qwen3.8-27B-ODP-<FORMAT>.gguf` from the matching final export at `3/checkpoints/prefill-gguf`. Each prefiller uses four refresh rounds of 50 updates. The embedding, head and recurrent weights come from the corresponding quantized decoder and stay frozen. Norms and projections train separately.
- `chat_template.jinja`, the BF16 projector and optional standalone BF16 model from [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B/tree/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0). Convert the full local Hugging Face snapshot with llama.cpp's converter dependencies installed. Keep the MTP tensors.

```sh
cp "$HF_SNAPSHOT/chat_template.jinja" "$ROOT/weights/"
python "$LLAMA/convert_hf_to_gguf.py" "$HF_SNAPSHOT" --outtype bf16 --outfile "$ROOT/weights/Qwen3.8-27B-BF16-mtp.gguf"
python "$LLAMA/convert_hf_to_gguf.py" "$HF_SNAPSHOT" --mmproj --outtype bf16 --outfile "$ROOT/weights/mmproj-Qwen3.8-27B-BF16.gguf"
```

## Run and inspect

```sh
cd "$ROOT/evals/pagoda"
tmux new-session -d -s pagoda-odp -c "$PWD" 'bash launch.sh ../../runs/pagoda-mtp2-ctx1'
python report.py ../../runs/pagoda-mtp2-ctx1
python monitor.py ../../runs/pagoda-mtp2-ctx1 --watch 10
tail -f ../../runs/pagoda-mtp2-ctx1/queue.log
python report.py ../../runs/pagoda-mtp2-ctx1 --audit --export
```

The default queue runs the IQ2_XS pair and the three remaining decoder controls. For only the IQ2_S decoder without a prefiller, run `bash launch.sh ../../runs/pagoda-mtp2-ctx1-iq2s --arms iq2_s` in a separate session from the same directory. It uses the same three reasoning efforts, MTP and checkpoint settings as the full sweep.

Run each new prefiller in a separate queue. Provide the SHA-256 from the verified training export. The launcher checks the transferred file and records its digest in the queue manifest. Substitute `odp_iq3_xxs` or `odp_iq3_s` with its corresponding digest and output directory for the other pairs.

```sh
bash launch.sh ../../runs/pagoda-mtp2-ctx1-odp_iq2_s_step50 --arms odp_iq2_s_step50 --prefiller-sha256 "$DIGEST"
```

For calibration use `python probe.py "$ROOT" "$ROOT/runs/pilot" odp-1 odp-2 odp-3 decoder-1 decoder-2 decoder-3`. Run calibration and the sweep separately.

Re-running the same queue skips completed configurations. A failed trial is archived with a timestamp before a new attempt. Already completed turns of an interrupted trial are not replayed. Keep `queue.json`, `verified.jsonl`, the source revision, patch and build together. A changed experiment definition requires a new output directory.

## Timing records

- `task_s` is monotonic wall time from agent launch through the final review, including inference, counting, tools, rendering and client overhead. `load_s` measures server startup. `wall_s` includes startup, browser setup, task, final capture and shutdown.
- `turns.jsonl` contains per-call elapsed time, the first nonempty reasoning, text or tool-call delta, token accounting and llama.cpp timings. `first_delta_s` starts at the generation request and excludes pre-counting. `model_s` covers the HTTP generation stream, including transport. The server's prompt and decode timers are separate observations. They overlap the HTTP wall clock.
- Every trial keeps exact commands, server logs, props, compressed request JSON and time-stamped stream events, Pi messages, tool events, HTML revisions and real screenshots. Treat the raw artifacts as private, untrusted model output. `result.json` records timing totals and final browser diagnostics. A budget exit can leave an incomplete artifact.
- `report.py --audit --export` checks completed requests, streams and artifacts and writes summary, turn and paired CSVs plus a static screenshot gallery. The paired wall-time ratio is ODP divided by decoder-only. The agents can take different trajectories. This ratio alone cannot isolate pure weight-transfer overhead.

## Live progress

From the repository root, run `python3 evals/pagoda/monitor.py runs/pagoda-mtp2-ctx1` for one snapshot. Add `--watch 10` to refresh every ten seconds or `--json` for machine-readable counters. The monitor only reads the local files, so it can also run on a synchronized copy. Use `--all-stages` to display the 24 arms in a combined trial directory. Use `--readme README.md` to replace the marked progress section. The monitor uses the latest server count and excludes unconfirmed tokens in a streaming response.

## Public results

Run `python evals/pagoda/export.py runs/pagoda-mtp2-ctx1 results/pagoda-mtp2-ctx1` from the repository root in the Pagoda environment. It audits completed trials, writes summary, per-turn and paired CSVs and encodes a silent MP4 from each recorded browser history. The last captured PNG is available separately. A blank capture or a browser error is part of the result. The exporter never executes generated HTML.

Append `--include runs/pagoda-mtp2-ctx1-odp_iq2_s` for each additional queue in the comparison. The exporter checks the model hashes, inference build, template, agent, prompt, seed and limits across queues and rejects duplicate trials. The paired CSV reports the difference between each NVFP4 trajectory and its own control at the same reasoning effort. Its step column counts decoder-specific optimizer updates.

Each frame plays for half a second. The strip below the unmodified browser viewport shows actual elapsed task time, turn, context after that response and source revision. The replay compresses gaps between revisions. Use the CSV wall times for performance comparisons. Keep the raw run directory private. To link exported files in the progress table, pass `--artifacts results/pagoda-mtp2-ctx1 --readme README.md` to the monitor from the repository root.

The summary reports server prefill and decode time, HTTP model time, task time, server load and end-to-end wall time in seconds. These clocks overlap. `processed` counts all prompt tokens actually evaluated across turns and can exceed the context limit many times. `cached` counts prompt tokens the server reused. `unique_images_verified` counts distinct screenshot hashes found in actual model requests. `reviews` counts mandatory review attempts. A budget exit can omit one or both reviews. Per-turn `prompt_ms` and `predicted_ms` use milliseconds. All paired deltas subtract IQ2_XS alone from the paired arm at the same reasoning effort.

The live table shows prefill, decode, tool calls and total task time in minutes. The two server timers update after a complete response. `tool_s` is the union of Pi tool execution intervals, including browser capture during the call. Concurrent tools count once. `browser_s` measures captures and overlaps with `tool_s`. Total time uses the agent wall clock and includes counting, network and client overhead. It excludes server startup. Use `total_s` in the CSV for the full trial including startup and shutdown.

The 132,000-token cap applies to each full rendered context including its response. `context` is the last confirmed occupancy, `peak_context` is the largest occupancy of any completed response and `generated` is cumulative output. When a 32,768-token response ends mid-reasoning or mid-tool-call, the next request can omit that incomplete content. Cumulative output can therefore exceed 132,000. The per-turn `prompt_delta` is the new rendered prompt length minus the previous response's total context and can be negative. `length_stops` counts all responses that reached their output allowance.

Qwen3.8 [preserves previous reasoning by default](https://huggingface.co/Qwen/Qwen3.8-27B#preserved-thinking) and the gateway explicitly requests it. Pi's pinned OpenAI adapter skips assistant messages with neither ordinary text nor a tool call, even if they contain reasoning. `omitted_from_next_request` checks reasoning-only responses against the next serialized request. The summary counts these replies and their generated tokens in `omitted_replies` and `omitted_response_tokens`. Those tokens still contribute to decode time and cumulative output. The final response has no subsequent generation to check.

`median_followup_ttft_s` excludes the opening request. `omitted_decode_s` sums server decode time for omitted replies and is included in `decode_s`. The paired CSV reports tool, decode, prefill and task time differences in seconds.

After exporting, run `python evals/pagoda/collage.py results/pagoda-mtp2-ctx1` in the same Playwright environment. The script renders one offline PNG per decoder with task wall time below each capture. Decoder-only results appear first in each figure, with the corresponding trained NVFP4 prefiller below. Rerun the monitor with `--artifacts` to link these figures and the original full-size captures.

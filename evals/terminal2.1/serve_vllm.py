"""Start one local Qwen3.8 vLLM replica for a Terminal-Bench comparison."""

import argparse
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL = "Qwen3.8-27B"


def main(args):
    model = args.prefiller if args.role == "producer" else args.decoder
    decoder_config = json.loads((args.decoder / "config.json").read_text())
    config = json.loads((model / "config.json").read_text())
    for key in (
        "architectures",
        "vocab_size",
        "hidden_size",
        "num_hidden_layers",
        "num_key_value_heads",
        "head_dim",
        "layer_types",
        "linear_num_key_heads",
        "linear_num_value_heads",
        "linear_key_head_dim",
        "linear_value_head_dim",
        "linear_conv_kernel_dim",
        "rope_parameters",
    ):
        if config.get(key) != decoder_config.get(key):
            raise ValueError(f"Different P/D architecture field {key}")
    if decoder_config["architectures"] != ["Qwen3_5ForCausalLM"] or decoder_config["num_hidden_layers"] != 64:
        raise ValueError("This worker is for Qwen3.8-27B")
    if args.role == "producer":
        if (
            config.get("prefiller_activation_observer_mode") != "ggml"
            or config.get("prefiller_shared_decoder_norms") is not False
        ):
            raise ValueError("Expected the matched ggml NVFP4 export with independent norms")
    python = args.refill / "serving/.venv-vllm-dev/bin/python"
    os.environ.update(
        PYTHONPATH=os.pathsep.join(map(str, (HERE, args.refill / "third_party/vllm", args.refill))),
        PATH=f"{python.parent}:{os.environ['PATH']}",
        CUDA_VISIBLE_DEVICES=str(args.gpu),
        HF_HUB_OFFLINE="1",
        VLLM_NO_USAGE_STATS="1",
        VLLM_USE_V2_MODEL_RUNNER="0",
        VLLM_HOST_IP="127.0.0.1",
        VLLM_NIXL_SIDE_CHANNEL_HOST="127.0.0.1",
        VLLM_NIXL_SIDE_CHANNEL_PORT=str(args.port + 100),
        VLLM_SSM_CONV_STATE_LAYOUT="DS",
        PYTORCH_ALLOC_CONF="backend:native,expandable_segments:False",
        NIXL_UCX_DEEPBIND="1",
        UCX_TLS="cuda_ipc,cuda_copy,sm,self,tcp",
        UCX_RCACHE_MAX_UNRELEASED="1024",
        OMP_NUM_THREADS="4",
        ODP_Q8_LIB=str(args.q8.resolve()),
        ODP_QUANT="nvfp4" if args.role == "producer" else "q8_1",
    )
    os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    cmd = [
        str(python),
        "-m",
        "vllm.entrypoints.cli.main",
        "serve",
        str(model),
        "--tokenizer",
        str(args.decoder),
        "--served-model-name",
        MODEL,
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--dtype",
        "bfloat16",
        "--worker-cls",
        "quant_worker.QuantWorker",
        "--max-model-len",
        "131072",
        "--max-num-batched-tokens",
        "8192",
        "--max-num-seqs",
        str(args.slots),
        "--kv-cache-memory-bytes",
        str(80 << 30),
        "--gpu-memory-utilization",
        "0.92",
        "--attention-backend",
        "FLASH_ATTN",
        "--no-async-scheduling",
        "--generation-config",
        "vllm",
        "--reasoning-parser",
        "qwen3",
        "--enable-request-id-headers",
        "--no-enable-prefix-caching",
        "--seed",
        "20261024",
        "--compilation-config",
        json.dumps(
            dict(
                mode=0,
                cudagraph_mode="FULL_DECODE_ONLY",
                cudagraph_capture_sizes=list(range(1, args.slots + 1)),
            )
        ),
    ]
    if args.role != "control":
        # The connector includes the checkpoint path in its compatibility hash.
        # Check architecture above, then let NIXL validate the actual cache layout.
        transfer = dict(
            kv_connector="NixlConnector",
            kv_role=f"kv_{args.role}",
            kv_buffer_device="cuda",
            kv_load_failure_policy="fail",
            kv_connector_extra_config=dict(enforce_handshake_compat=False),
        )
        cmd.extend(["--kv-transfer-config", json.dumps(transfer)])
    os.execv(python, cmd)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--refill", type=Path, required=True)
    p.add_argument("--q8", type=Path, required=True)
    p.add_argument("--role", choices=["control", "consumer", "producer"], required=True)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--gpu", type=int, required=True)
    p.add_argument("--decoder", type=Path, required=True)
    p.add_argument("--prefiller", type=Path)
    p.add_argument("--slots", type=int, default=8)
    args = p.parse_args()
    if args.role == "producer" and not args.prefiller:
        p.error("--prefiller required on producer")
    main(args)

"""Check the Qwen3.8 campaign's decoder and final prefiller before 1P1D evaluation."""

import argparse
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def verify(directory, files):
    for name, info in files.items():
        path = directory / name
        if path.stat().st_size != info["size"]:
            raise ValueError(f"Unexpected size for {path}")
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != info["sha256"]:
                raise ValueError(f"Unexpected hash for {path}")


def check(decoder, stage):
    state = read(stage / "state.json")
    experiment = state["contract"]["experiment"]
    if state["phase"] != "complete" or experiment["training_steps"] * experiment["turns"] != 200:
        raise ValueError("Expected the completed 200-step experiment")
    sources = experiment["models"]
    exported = read(decoder / "export.json")
    digest = sources["decode_gguf"]["sha256"]
    if (
        digest != exported["identity"]["gguf_sha256"]
        or not exported["identity"]["text_only"]
        or exported["tensors"] != 851
        or exported["dtype"] != "bfloat16"
    ):
        raise ValueError("Expected the BF16 text export of the decoder used for training")
    weights = state["artifacts"]["nvfp4"]["files"]
    prefiller = stage / "checkpoints/prefill-nvfp4"
    manifest = read(stage / "checkpoints/prefill-gguf/export_manifest.json")
    validation = read(prefiller / "export_validation.json")
    if (
        manifest["byte_verification"] != "passed"
        or manifest["requantized"]
        or manifest["global_scales_changed"]
        or validation["structural_validation"] != "passed"
        or validation["packed_nvfp4_linears"] != 400
        or validation["shared_decoder_norms"]
        or validation["activation"] != "ggml-nvfp4"
    ):
        raise ValueError("Expected validated NVFP4 export with independent norms")
    verify(decoder, sources["decoder"]["files"])
    verify(prefiller, weights)
    return dict(
        tag=manifest["tag"],
        decoder_gguf_sha256=digest,
        decoder_export_sha256=sources["decoder"]["sha256"],
        prefiller_sha256=weights["model.safetensors"]["sha256"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--decoder", type=Path, required=True)
    p.add_argument("--stage", type=Path, required=True, help="Final refresh directory with state.json")
    args = p.parse_args()
    print(json.dumps(check(args.decoder, args.stage), indent=2))

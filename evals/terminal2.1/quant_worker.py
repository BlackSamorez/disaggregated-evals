"""Single-GPU vLLM worker for the Qwen3.8 27B GSQ-RCO experiments."""

import os
from collections import Counter

from vllm.v1.worker.gpu_worker import Worker

from ggml_q8 import q8_1


def quantize_input(layer, args):
    return (q8_1(args[0]), *args[1:])


def quantize_head(layer, args):
    return (args[0], q8_1(args[1]), *args[2:])


class QuantWorker(Worker):
    def load_model(self, *, load_dummy_weights=False):
        role = os.environ["ODP_QUANT"]
        if role == "nvfp4":
            from training.quantizers.ggml import install_rollout_quantizer

            install_rollout_quantizer()
        elif role != "q8_1":
            raise ValueError(f"Unexpected role {role}")
        super().load_model(load_dummy_weights=load_dummy_weights)
        model = self.model_runner.get_model()
        # The fused projections all have the same activation scheme. The BF16
        # recurrent in_proj_ba shares their input and must see the original.
        expected = {
            "mlp.gate_up_proj": 64,
            "mlp.down_proj": 64,
            "self_attn.qkv_proj": 16,
            "self_attn.o_proj": 16,
            "linear_attn.in_proj_qkvz": 48,
            "linear_attn.out_proj": 48,
        }
        seen = Counter()
        for name, layer in model.named_modules():
            suffix = name.split(".", 3)[-1]
            if suffix not in expected:
                continue
            seen[suffix] += 1
            if role == "q8_1":
                layer.register_forward_pre_hook(quantize_input)
            elif type(getattr(layer, "scheme", None)).__name__ != "CompressedTensorsW4A4Fp4":
                raise ValueError(f"NVFP4 projection missing at {name}")
        if seen != expected:
            raise RuntimeError(f"Unexpected Qwen3.8 projection layout {seen}")
        model.logits_processor.register_forward_pre_hook(quantize_head)
        print(
            f"ODP activation audit: {role} on {sum(seen.values())} fused projections, Q8_1 head", flush=True
        )

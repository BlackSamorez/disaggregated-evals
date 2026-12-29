"""Pagoda comparisons in increasing decoder precision."""

MODEL = "Qwen3.8-27B"
EFFORTS = ("low", "medium", "xhigh")
COMPARISONS = (
    ("decoder", "odp"),
    ("iq2_s", "odp_iq2_s"),
    ("iq3_xxs", "odp_iq3_xxs"),
    ("iq3_s", "odp_iq3_s"),
)

BF16 = MODEL + "-BF16-mtp.gguf"
LABELS = {}
DECODERS = {}
PREFILLERS = {}
for control, paired in COMPARISONS:
    tag = "IQ2_XS" if control == "decoder" else control.upper()
    LABELS[control] = tag
    LABELS[paired] = tag + " + NVFP4"
    DECODERS[control] = DECODERS[paired] = f"{MODEL}-GSQ-RCO-{tag}-mtp.gguf"
    PREFILLERS[paired] = f"{MODEL}-ODP-{tag}.gguf"
LABELS["bf16"] = "BF16"
DECODERS["bf16"] = BF16

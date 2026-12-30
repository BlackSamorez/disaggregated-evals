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
STEPS = {}
GROUPS = {}
for control, final in COMPARISONS:
    tag = "IQ2_XS" if control == "decoder" else control.upper()
    LABELS[control] = tag
    DECODERS[control] = f"{MODEL}-GSQ-RCO-{tag}-mtp.gguf"
    GROUPS[control] = [control]
    for step in (0, 50, 100, 150, 200):
        # Preserve the names of the original 200-update results.
        paired = final if step == 200 else f"{final}_step{step}"
        suffix = "" if step == 200 else f"-step{step}"
        STEPS[paired] = step
        GROUPS[control].append(paired)
        LABELS[paired] = f"{tag} + NVFP4 ({step})"
        DECODERS[paired] = DECODERS[control]
        PREFILLERS[paired] = f"{MODEL}-ODP-{tag}{suffix}.gguf"
LABELS["bf16"] = "BF16"
DECODERS["bf16"] = BF16

"""Strict restoration of this project's unsharded classification checkpoints."""
from pathlib import Path


def restore_classification_checkpoint(model, checkpoint):
    """Restore every tensor, including legacy LayerNorm gamma/beta names.

    Trainer's raw non-strict load can leave unmatched tensors at their final
    epoch values. Reject missing/unexpected keys and shape differences before
    modifying the model. This helper supports the project's ordinary models,
    not adapters, sharded checkpoints or distributed FSDP/DeepSpeed state.
    """
    checkpoint = Path(checkpoint)
    from safetensors.torch import load_file
    weights = checkpoint / "model.safetensors"
    if not weights.is_file():
        raise RuntimeError(f"Expected an unsharded safetensors checkpoint: {weights}")
    state = load_file(str(weights), device="cpu")
    expected = model.state_dict()
    converted, renamed = {}, {}
    for key, tensor in state.items():
        target = key
        if key not in expected:
            for old, new in (("LayerNorm.gamma", "LayerNorm.weight"),
                             ("LayerNorm.beta", "LayerNorm.bias")):
                if key.endswith(old):
                    target = key[:-len(old)] + new
                    break
        if target in converted:
            raise RuntimeError(f"Checkpoint name collision: {target}")
        converted[target] = tensor
        if target != key:
            renamed[key] = target
    missing = sorted(set(expected) - set(converted))
    unexpected = sorted(set(converted) - set(expected))
    if missing or unexpected:
        raise RuntimeError(f"Checkpoint mismatch: missing={missing}, unexpected={unexpected}")
    mismatched = [key for key in expected if expected[key].shape != converted[key].shape]
    if mismatched:
        raise RuntimeError(f"Checkpoint tensor shape mismatch: {mismatched}")
    model.load_state_dict(converted, strict=True)
    return {"checkpoint": str(checkpoint), "tensor_keys_restored": len(converted),
            "legacy_keys_renamed": renamed, "strict_restore": True}

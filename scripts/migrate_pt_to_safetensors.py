"""One-shot migration utility: convert a legacy .pt checkpoint to .safetensors.

Usage:
    python scripts/migrate_pt_to_safetensors.py \
        --input checkpoints/best_model.pt \
        --output checkpoints/best_model.safetensors

The input file is loaded with a restricted unpickler that only resolves tensor
reconstruction globals, then re-saved as a safetensors file with placeholder
metadata so it passes load_checkpoint validation.
The original .pt file is NOT deleted; move it to archive/ manually after verifying.

See docs/SECURITY.md — AD-4 forbids .pt files in production paths.
"""

import argparse
import os
import sys
from typing import Any

import torch

from atlas_wm.checkpointing.io import make_metadata, save_checkpoint
from atlas_wm.checkpointing.safe_torch_load import RestrictedPickleModule
from atlas_wm.utils.paths import (
    UnsafePathError,
    existing_file,
    normalize_path,
    reject_unsafe_path_string,
)


def load_legacy_torch_checkpoint(path: str) -> Any:
    """Load a legacy ``.pt`` / ``.pth`` file with the restricted unpickler.

    ``torch.load(..., weights_only=True)`` cannot be combined with an explicit
    ``pickle_module`` on current PyTorch, so safety is enforced by
    :class:`RestrictedPickleModule` rather than the default weights-only path.
    """
    if not (path.endswith(".pt") or path.endswith(".pth")):
        raise ValueError(f"legacy checkpoint must end with .pt or .pth, got {path!r}")
    resolved = existing_file(path)
    return torch.load(
        resolved,
        map_location="cpu",
        pickle_module=RestrictedPickleModule,
        weights_only=False,
    )


def migrate(input_path: str, output_path: str) -> None:
    try:
        reject_unsafe_path_string(input_path)
        reject_unsafe_path_string(output_path)
    except UnsafePathError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)

    if not input_path.endswith(".pt") and not input_path.endswith(".pth"):
        print(f"ERROR: input must be a .pt or .pth file, got: {input_path!r}", file=sys.stderr)
        sys.exit(1)

    if not output_path.endswith(".safetensors"):
        print(f"ERROR: output must end with .safetensors, got: {output_path!r}", file=sys.stderr)
        sys.exit(1)

    if not os.path.exists(input_path):
        print(f"ERROR: input file not found: {input_path!r}", file=sys.stderr)
        sys.exit(1)

    input_path = normalize_path(input_path)
    output_path = normalize_path(output_path)

    print(f"Loading {input_path!r} with restricted unpickler ...")
    raw = load_legacy_torch_checkpoint(input_path)

    if not isinstance(raw, dict):
        print(f"ERROR: expected a dict, got {type(raw).__name__}", file=sys.stderr)
        sys.exit(1)

    # Detect nested format: {"encoder": OrderedDict, "dynamics": OrderedDict, ...}
    if "encoder" in raw and "dynamics" in raw and isinstance(raw["encoder"], dict):
        print("Detected nested checkpoint format — flattening encoder.* / dynamics.*")
        state_dict = {
            **{f"encoder.{k}": v for k, v in raw["encoder"].items()},
            **{f"dynamics.{k}": v for k, v in raw["dynamics"].items()},
        }
    else:
        state_dict = raw

    non_tensor_keys = [k for k, v in state_dict.items() if not hasattr(v, "shape")]
    if non_tensor_keys:
        print(f"ERROR: non-tensor values found for keys: {non_tensor_keys}", file=sys.stderr)
        sys.exit(1)

    metadata = make_metadata(
        model_class="ContinuousEncoder+StructuredDynamics",
        config={"migrated_from": input_path},
        env_hash="migrated-from-pt",
    )

    print(f"Saving to {output_path!r} ...")
    save_checkpoint(state_dict, output_path, metadata)
    print(f"Migration complete. Move {input_path!r} to archive/ and update .gitignore.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Migrate .pt checkpoint to .safetensors")
    parser.add_argument("--input", required=True, help="Path to .pt or .pth input file")
    parser.add_argument("--output", required=True, help="Path to .safetensors output file")
    args = parser.parse_args()
    migrate(args.input, args.output)


if __name__ == "__main__":
    main()

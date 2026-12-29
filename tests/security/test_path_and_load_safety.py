"""Regression tests for path containment and restricted checkpoint loading."""

from __future__ import annotations

import io
import os
import pickle
from pathlib import Path

import numpy as np
import pytest
import torch
from migrate_pt_to_safetensors import load_legacy_torch_checkpoint, migrate
from safetensors.torch import save_file
from train import load_config

from atlas_wm.checkpointing.io import UnsafeFormatError, load_checkpoint, save_checkpoint
from atlas_wm.checkpointing.safe_torch_load import RestrictedUnpickler
from atlas_wm.checkpointing.signing import build_manifest, verify_manifest, write_manifest
from atlas_wm.data.dataset import ATLASDataset
from atlas_wm.utils.paths import (
    UnsafePathError,
    resolve_config_base,
    safe_basename,
    safe_join,
)

KEY = bytes.fromhex("deadbeef" * 8)
META = {
    "model_class": "M",
    "git_sha": "x",
    "config_hash": "y",
    "env_hash": "z",
    "trained_at_utc": "t",
    "atlas_schema_version": "3.0.0",
}


def _write_split(data_dir: Path, split: str = "train", n: int = 8) -> None:
    rng = np.random.default_rng(0)
    obs = rng.uniform(0, 20, size=(n, 6)).astype(np.float32)
    np.save(data_dir / f"{split}_obs.npy", obs)
    np.save(data_dir / f"{split}_actions.npy", rng.standard_normal((n, 8)).astype(np.float32))
    np.save(data_dir / f"{split}_next_obs.npy", obs + 0.1)


class TestSafeJoin:
    def test_joins_plain_filename(self, tmp_path):
        target = tmp_path / "train_obs.npy"
        target.write_bytes(b"abc")
        resolved = safe_join(str(tmp_path), "train_obs.npy")
        assert resolved == str(target.resolve())

    def test_rejects_parent_traversal(self, tmp_path):
        with pytest.raises(UnsafePathError):
            safe_join(str(tmp_path), "..", "secret.txt")

    def test_rejects_absolute_child(self, tmp_path):
        with pytest.raises(UnsafePathError):
            safe_join(str(tmp_path), "/etc/passwd")

    def test_rejects_separator_in_name(self, tmp_path):
        with pytest.raises(UnsafePathError):
            safe_basename("nested/file.npy")

    def test_rejects_nul_byte(self, tmp_path):
        with pytest.raises(UnsafePathError):
            safe_join(str(tmp_path), "train\x00.npy")

    def test_rejects_symlink_escape(self, tmp_path):
        outside = tmp_path / "outside"
        outside.mkdir()
        secret = outside / "secret.npy"
        secret.write_bytes(b"nope")
        base = tmp_path / "data"
        base.mkdir()
        (base / "train_obs.npy").symlink_to(secret)
        with pytest.raises(UnsafePathError):
            safe_join(str(base), "train_obs.npy")


class TestConfigBaseResolution:
    def test_allows_parent_base_used_by_experiment_configs(self, tmp_path):
        configs = tmp_path / "configs"
        experiments = configs / "experiments"
        experiments.mkdir(parents=True)
        (configs / "base.yaml").write_text("model:\n  d_dynamic: 32\n")
        cfg_path = experiments / "exp.yaml"
        cfg_path.write_text("_base: ../base.yaml\nmodel:\n  d_dynamic: 16\n")
        resolved = resolve_config_base(str(cfg_path), "../base.yaml")
        assert Path(resolved) == (configs / "base.yaml").resolve()
        merged = load_config(str(cfg_path))
        assert merged["model"]["d_dynamic"] == 16

    def test_rejects_absolute_base(self, tmp_path):
        cfg_path = tmp_path / "exp.yaml"
        cfg_path.write_text("model: {}\n")
        with pytest.raises(UnsafePathError, match="relative"):
            resolve_config_base(str(cfg_path), "/etc/passwd")

    def test_rejects_escape_above_parent(self, tmp_path):
        configs = tmp_path / "configs"
        experiments = configs / "experiments"
        experiments.mkdir(parents=True)
        cfg_path = experiments / "exp.yaml"
        cfg_path.write_text("_base: ../../outside.yaml\n")
        (tmp_path / "outside.yaml").write_text("x: 1\n")
        with pytest.raises(UnsafePathError, match="outside"):
            resolve_config_base(str(cfg_path), "../../outside.yaml")


class TestDatasetPathContainment:
    def test_loads_split_inside_data_dir(self, tmp_path):
        _write_split(tmp_path)
        ds = ATLASDataset(str(tmp_path), split="train")
        assert len(ds) == 8

    def test_rejects_invalid_split_before_path_join(self, tmp_path):
        _write_split(tmp_path)
        with pytest.raises(ValueError, match="split"):
            ATLASDataset(str(tmp_path), split="../train")


class TestManifestFilenameContainment:
    def test_rejects_traversal_filename_in_manifest(self, tmp_path):
        ckpt = tmp_path / "ckpts"
        ckpt.mkdir()
        save_file({"w": torch.zeros(2)}, str(ckpt / "model.safetensors"))
        manifest = build_manifest(str(ckpt), KEY)
        # Craft a traversal entry and re-sign so HMAC of the files dict matches.
        from atlas_wm.checkpointing.signing import _hmac_bytes, _serialize_files

        manifest["files"]["../outside.safetensors"] = "00" * 32
        manifest["manifest_hmac"] = _hmac_bytes(_serialize_files(manifest["files"]), KEY)
        mp = ckpt / "manifest.sig"
        write_manifest(str(mp), manifest)
        mismatches = verify_manifest(str(mp), KEY)
        assert any(
            "outside.safetensors" in m.path
            or "filename" in m.reason.lower()
            or "bare" in m.reason.lower()
            or "basename" in m.reason.lower()
            or "expected a bare" in m.reason
            for m in mismatches
        )


class TestCheckpointPathValidation:
    def test_rejects_nul_in_checkpoint_path(self, tmp_path):
        with pytest.raises(UnsafeFormatError):
            load_checkpoint("model\x00.safetensors", expected_model_class="M")

    def test_roundtrip_still_works(self, tmp_path):
        path = str(tmp_path / "model.safetensors")
        save_checkpoint({"w": torch.zeros(2)}, path, META)
        state, meta = load_checkpoint(
            path, expected_model_class="M", strict_env=False, allow_unsigned=True
        )
        assert "w" in state
        assert meta["model_class"] == "M"

    def test_rejects_safetensors_symlink_to_other_suffix(self, tmp_path):
        real = tmp_path / "payload.bin"
        real.write_bytes(b"not-a-checkpoint")
        link = tmp_path / "model.safetensors"
        link.symlink_to(real)
        with pytest.raises(UnsafeFormatError, match="safetensors"):
            load_checkpoint(
                str(link), expected_model_class="M", strict_env=False, allow_unsigned=True
            )


class TestRestrictedTorchLoad:
    def test_loads_plain_tensor_state_dict(self, tmp_path):
        path = tmp_path / "legacy.pt"
        torch.save({"w": torch.arange(4.0)}, path)
        loaded = load_legacy_torch_checkpoint(str(path))
        assert torch.equal(loaded["w"], torch.arange(4.0))

    def test_migrate_roundtrip(self, tmp_path):
        src = tmp_path / "legacy.pt"
        dst = tmp_path / "legacy.safetensors"
        torch.save({"encoder.w": torch.ones(2), "dynamics.w": torch.zeros(2)}, src)
        migrate(str(src), str(dst))
        state, meta = load_checkpoint(
            str(dst),
            expected_model_class="ContinuousEncoder+StructuredDynamics",
            strict_env=False,
            allow_unsigned=True,
        )
        assert "encoder.w" in state
        assert meta["env_hash"] == "migrated-from-pt"

    def test_rejects_crafted_pickle_global(self, tmp_path):
        class Evil:
            def __reduce__(self):
                return (os.system, ("echo pwned",))

        path = tmp_path / "evil.pt"
        # Bypass torch.save so the payload is a raw pickle with a dangerous global.
        path.write_bytes(pickle.dumps(Evil()))
        with pytest.raises(Exception):
            load_legacy_torch_checkpoint(str(path))

    def test_restricted_unpickler_blocks_os_system(self):
        payload = pickle.dumps(os.system)
        with pytest.raises(pickle.UnpicklingError, match="refusing to unpickle"):
            RestrictedUnpickler(io.BytesIO(payload)).load()

    def test_rejects_non_pt_suffix(self, tmp_path):
        path = tmp_path / "legacy.bin"
        path.write_bytes(b"xxxx")
        with pytest.raises(ValueError, match=r"\.pt"):
            load_legacy_torch_checkpoint(str(path))

from pathlib import Path

import pytest

from thermal_audit.config import Settings
from thermal_audit.weight_registry import WeightRegistry


def test_registry_lists_supported_files_recursively(tmp_path: Path):
    (tmp_path / "model.pt").write_bytes(b"weights")
    nested=tmp_path / "experiments"; nested.mkdir()
    (nested / "model.ckpt").write_bytes(b"checkpoint")
    (tmp_path / "notes.txt").write_text("ignore")

    items=WeightRegistry(Settings(weights_dir=tmp_path)).list()

    assert [item.id for item in items] == ["experiments/model.ckpt", "model.pt"]
    assert items[1].size_bytes == len(b"weights")


def test_registry_resolves_id_and_rejects_unknown(tmp_path: Path):
    (tmp_path / "model.pt").write_bytes(b"weights")
    registry=WeightRegistry(Settings(weights_dir=tmp_path))

    assert registry.resolve("model.pt").path == (tmp_path / "model.pt").resolve()
    with pytest.raises(KeyError):
        registry.resolve("../outside.pt")

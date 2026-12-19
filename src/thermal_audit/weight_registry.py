from dataclasses import dataclass
from pathlib import Path

from thermal_audit.config import Settings

SUPPORTED_SUFFIXES = {".pt", ".pth", ".ckpt", ".jit", ".torchscript"}


@dataclass(frozen=True)
class WeightFile:
    id: str
    filename: str
    path: Path
    size_bytes: int
    format: str

    def as_dict(self) -> dict[str, str | int]:
        return {
            "id": self.id,
            "filename": self.filename,
            "size_bytes": self.size_bytes,
            "format": self.format,
            "loader": "auto (TorchScript, full nn.Module, supervised late-fusion multiclass, PatchCore v2); інші state_dict потребують архітектури",
        }


class WeightRegistry:
    """Lists weight artifacts under the configured folder and resolves safe IDs."""

    def __init__(self, settings: Settings):
        self.root = settings.weights_dir.resolve()

    def list(self) -> list[WeightFile]:
        if not self.root.exists():
            return []
        files = []
        for path in sorted(self.root.rglob("*")):
            resolved = path.resolve()
            if not path.is_file() or path.suffix.lower() not in SUPPORTED_SUFFIXES or not resolved.is_relative_to(self.root):
                continue
            relative = path.relative_to(self.root).as_posix()
            files.append(
                WeightFile(
                    id=relative,
                    filename=path.name,
                    path=resolved,
                    size_bytes=resolved.stat().st_size,
                    format=path.suffix.lower().lstrip("."),
                )
            )
        return files

    def resolve(self, weight_id: str) -> WeightFile:
        for entry in self.list():
            if entry.id == weight_id:
                return entry
        raise KeyError(f"Вагу з id '{weight_id}' не знайдено у папці {self.root}.")

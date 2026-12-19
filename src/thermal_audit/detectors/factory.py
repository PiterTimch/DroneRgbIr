from thermal_audit.config import Settings
from thermal_audit.domain.interfaces import BaseDetector
from pathlib import Path


class DetectorFactory:
    @staticmethod
    def create(settings: Settings, weights_path: Path | None = None) -> BaseDetector:
        if settings.model_type == "auto":
            if weights_path is None:
                raise ValueError("Для автоматичного вибору моделі потрібен файл ваг із папки weights/.")
            import torch
            from thermal_audit.detectors.patchcore import PatchCoreDetector
            from thermal_audit.detectors.supervised_pt import SupervisedPtDetector
            try:
                scripted = torch.jit.load(str(weights_path), map_location="cpu")
                return SupervisedPtDetector(settings, model=scripted, weights_path=weights_path)
            except Exception:
                checkpoint = torch.load(weights_path, map_location="cpu", weights_only=False)
            if isinstance(checkpoint, dict) and checkpoint.get("version") == 2 and {"rgb", "ir"}.issubset(checkpoint.get("banks", {})):
                return PatchCoreDetector(settings, checkpoint_path=weights_path, checkpoint=checkpoint)
            if isinstance(checkpoint, dict) and isinstance(checkpoint.get("state_dicts"), dict):
                from thermal_audit.detectors.multiclass_late import MultiClassLateDetector
                return MultiClassLateDetector(settings, checkpoint, weights_path)
            if isinstance(checkpoint, torch.nn.Module):
                return SupervisedPtDetector(settings, model=checkpoint, weights_path=weights_path)
            return SupervisedPtDetector(settings, checkpoint=checkpoint, weights_path=weights_path)
        if settings.model_type == "supervised_pt":
            import torch
            if weights_path is not None:
                try:
                    checkpoint = torch.load(weights_path, map_location="cpu", weights_only=False)
                except Exception:
                    checkpoint = None
                if isinstance(checkpoint, dict) and isinstance(checkpoint.get("state_dicts"), dict):
                    from thermal_audit.detectors.multiclass_late import MultiClassLateDetector
                    return MultiClassLateDetector(settings, checkpoint, weights_path)
            from thermal_audit.detectors.supervised_pt import SupervisedPtDetector
            return SupervisedPtDetector(settings, weights_path=weights_path)
        if settings.model_type == "patchcore":
            from thermal_audit.detectors.patchcore import PatchCoreDetector
            return PatchCoreDetector(settings, checkpoint_path=weights_path)
        raise ValueError(f"Невідомий тип моделі: {settings.model_type}")

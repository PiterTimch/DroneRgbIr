from thermal_audit.config import Settings
from thermal_audit.domain.interfaces import BaseDetector


class DetectorFactory:
    @staticmethod
    def create(settings: Settings) -> BaseDetector:
        if settings.model_type == "supervised_pt":
            from thermal_audit.detectors.supervised_pt import SupervisedPtDetector
            return SupervisedPtDetector(settings)
        if settings.model_type == "patchcore":
            from thermal_audit.detectors.patchcore import PatchCoreDetector
            return PatchCoreDetector(settings)
        raise ValueError(f"Невідомий тип моделі: {settings.model_type}")

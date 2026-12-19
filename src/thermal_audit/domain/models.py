from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np
from pydantic import BaseModel, Field


@dataclass(frozen=True)
class ImagePair:
    rgb_bytes: bytes
    ir_bytes: bytes
    sample_id: str = "sample"


class QuantMetrics(BaseModel):
    condition_category: str
    thermal_defect_area_percent: float
    thermal_zones_count: int
    thermal_largest_zone_percent: float
    thermal_top_zones_percent: list[float] = Field(default_factory=list)
    thermal_anomaly_score: float
    thermal_score_to_normal_ratio: float
    ir_thermal_contrast_z: float
    ir_anomaly_minus_background_norm: float
    ir_mean_norm: float
    ir_std_norm: float
    ir_p95_norm: float
    visual_defect_area_percent: float
    visual_anomaly_score: float
    visual_score_to_normal_ratio: float
    reference_bank_vectors: dict[str, int] = Field(default_factory=dict)


@dataclass(frozen=True)
class DefectZone:
    area_percent: float
    pixel_count: int


@dataclass
class AnalysisResult:
    sample_id: str
    generated_at_utc: str
    amap_ir: np.ndarray
    amap_rgb: np.ndarray
    mask_ir: np.ndarray
    mask_rgb: np.ndarray
    quant_metrics: QuantMetrics
    panel_png_bytes: bytes
    class_findings: list[dict] = field(default_factory=list)
    analysis_kind: str = "binary"

    @classmethod
    def create(cls, **kwargs):
        kwargs.setdefault("generated_at_utc", datetime.now(timezone.utc).isoformat(timespec="seconds"))
        return cls(**kwargs)

    def as_dict(self) -> dict:
        return {"sample_id": self.sample_id, "generated_at_utc": self.generated_at_utc,
                "quant_metrics": self.quant_metrics.model_dump(), "panel_png_bytes": self.panel_png_bytes,
                "class_findings": self.class_findings, "analysis_kind": self.analysis_kind}


class AuditReport(BaseModel):
    markdown: str
    model_used: str

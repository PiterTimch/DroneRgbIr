import numpy as np
from scipy import ndimage

from thermal_audit.domain.models import QuantMetrics


def image_score(amap: np.ndarray) -> float:
    count = max(1, int(amap.size * .01))
    return float(np.partition(amap.ravel(), -count)[-count:].mean())


def region_mask(amap: np.ndarray, threshold: float, min_zone_px: int) -> tuple[np.ndarray, list[float]]:
    labels, count = ndimage.label(amap >= threshold)
    sizes = np.bincount(labels.ravel())[1:] if count else np.array([], dtype=int)
    keep = [i + 1 for i, size in enumerate(sizes) if size >= min_zone_px]
    mask = np.isin(labels, keep)
    areas = sorted((round(float(sizes[i - 1] / mask.size * 100), 3) for i in keep), reverse=True)
    return mask, areas


def build_metrics(ir: np.ndarray, amap_ir: np.ndarray, amap_rgb: np.ndarray,
                  mask_ir: np.ndarray, mask_rgb: np.ndarray, ir_threshold: float,
                  rgb_threshold: float, ir_normal: float = 1.0, rgb_normal: float = 1.0,
                  min_zone_px: int = 40, reference_vectors: dict[str, int] | None = None) -> QuantMetrics:
    ir_area = float(mask_ir.mean() * 100)
    rgb_area = float(mask_rgb.mean() * 100)
    ir_score, rgb_score = image_score(amap_ir), image_score(amap_rgb)
    ir_ratio, rgb_ratio = ir_score / max(ir_normal, 1e-6), rgb_score / max(rgb_normal, 1e-6)
    fg, bg = ir[mask_ir], ir[~mask_ir]
    delta = float(fg.mean() - bg.mean()) if fg.size and bg.size else 0.0
    contrast = abs(delta) / (float(bg.std()) + 1e-6) if fg.size and bg.size else 0.0
    if ir_area < .5 and ir_ratio < 1:
        category = "ЯВНИХ ТЕПЛОВИХ АНОМАЛІЙ НЕ ВИЯВЛЕНО (в межах еталонної вибірки)"
    elif ir_area < 3 or contrast < .8:
        category = "ЛОКАЛЬНІ ВІДХИЛЕННЯ (потребують інструментальної перевірки)"
    elif ir_area < 10:
        category = "ПІДВИЩЕНИЙ РІВЕНЬ ТЕПЛОВИХ АНОМАЛІЙ (рекомендоване детальне обстеження)"
    else:
        category = "ЗНАЧНІ ТЕПЛОВІ АНОМАЛІЇ (потребують першочергового обстеження)"
    labels, n = ndimage.label(mask_ir)
    zone_sizes = [int((labels == i).sum()) for i in range(1, n + 1) if (labels == i).sum() >= min_zone_px]
    zone_areas = sorted((round(v / mask_ir.size * 100, 3) for v in zone_sizes), reverse=True)
    return QuantMetrics(condition_category=category, thermal_defect_area_percent=round(ir_area, 3),
        thermal_zones_count=len(zone_areas), thermal_largest_zone_percent=zone_areas[0] if zone_areas else 0,
        thermal_top_zones_percent=zone_areas[:5], thermal_anomaly_score=round(ir_score, 4),
        thermal_score_to_normal_ratio=round(ir_ratio, 3), ir_thermal_contrast_z=round(contrast, 3),
        ir_anomaly_minus_background_norm=round(delta, 4), ir_mean_norm=round(float(ir.mean()), 4),
        ir_std_norm=round(float(ir.std()), 4), ir_p95_norm=round(float(np.percentile(ir, 95)), 4),
        visual_defect_area_percent=round(rgb_area, 3), visual_anomaly_score=round(rgb_score, 4),
        visual_score_to_normal_ratio=round(rgb_ratio, 3), reference_bank_vectors=reference_vectors or {})

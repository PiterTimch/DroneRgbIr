"""Inference adapter for experiment2's two-branch multi-class late-fusion checkpoints."""
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy import ndimage

from thermal_audit.config import Settings
from thermal_audit.detectors.base import build_metrics
from thermal_audit.domain.interfaces import BaseDetector
from thermal_audit.detectors.supervised_late_arch import MultiClassLateFusion
from thermal_audit.domain.models import AnalysisResult
from thermal_audit.visualization.panel_renderer import PanelRenderer

def _thermal_input(raw: np.ndarray, mode: str, sigma: float) -> np.ndarray:
    if mode == "minmax_frame":
        low, high = float(raw.min()), float(raw.max())
        return (raw - low) / (high - low) * 2 - 1 if high - low > 1e-8 else np.zeros_like(raw)
    if mode == "zscore_frame":
        return np.clip((raw - raw.mean()) / (raw.std() + 1e-6), -5, 5)
    if mode == "percentile_1_99":
        low, high = np.percentile(raw, [1, 99])
        return (np.clip(raw, low, high) - low) / max(1e-6, float(high - low)) * 2 - 1
    if mode == "bg_subtract":
        from scipy import ndimage
        residual = raw - ndimage.gaussian_filter(raw, sigma=sigma)
        return np.clip(residual / (residual.std() + 1e-6), -5, 5)
    raise ValueError(f"Невідомий режим нормалізації IR у checkpoint: {mode}")


def load_multiclass_pair(rgb_bytes: bytes, ir_bytes: bytes, size: int, ir_norm: str, ir_sigma: float):
    target = (size, size)
    with Image.open(BytesIO(rgb_bytes)) as image:
        rgb = np.asarray(image.convert("RGB").resize(target, Image.Resampling.BILINEAR), dtype=np.float32) / 255
    with Image.open(BytesIO(ir_bytes)) as image:
        if image.mode.startswith("I;16"):
            raw = np.asarray(image, dtype=np.float32) / 65535
        elif image.mode in ("I", "F"):
            raw = np.array(image, dtype=np.float32)
            peak = float(raw.max())
            raw /= 65535 if peak > 255 else 255 if peak > 1 else 1
        else:
            raw = np.array(image.convert("L"), dtype=np.float32) / 255
    with Image.fromarray(raw.astype(np.float32), mode="F") as image:
        ir = np.asarray(image.resize(target, Image.Resampling.BILINEAR), dtype=np.float32)
    display_ir = np.clip(ir, 0, 1)
    norm_ir = _thermal_input(ir, ir_norm, ir_sigma).astype(np.float32)
    mean = np.asarray([.485, .456, .406], np.float32)
    std = np.asarray([.229, .224, .225], np.float32)
    return rgb, display_ir, ((rgb - mean) / std).astype(np.float32), norm_ir


class MultiClassLateDetector(BaseDetector):
    def __init__(self, settings: Settings, checkpoint: dict, weights_path: Path | None = None):
        self.settings = settings
        self.device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                                   if settings.device == "auto" else settings.device)
        self.weights_path = weights_path or settings.supervised_weights_path
        self.model = MultiClassLateFusion(checkpoint).to(self.device).eval()
        self.renderer = PanelRenderer()

    def predict(self, rgb_bytes: bytes, ir_bytes: bytes, sample_id: str) -> AnalysisResult:
        model = self.model
        rgb, ir, rgb_net, ir_net = load_multiclass_pair(
            rgb_bytes, ir_bytes, model.img_size, model.ir_norm, model.ir_bg_sigma)
        rgb_t = torch.from_numpy(rgb_net).permute(2, 0, 1).unsqueeze(0).to(self.device)
        ir_t = torch.from_numpy(ir_net).unsqueeze(0).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            probabilities = model.probabilities(rgb_t, ir_t)[0].cpu().numpy()
        labels = probabilities.argmax(0).astype(np.uint8)
        # Scale the weak-component floor with the training frame size. A generic
        # 40 px anomaly threshold would erase the model's narrow crack class.
        min_component_pixels = max(2, int(round(model.min_class_pixels * (model.img_size / 256) ** 2 * .25)))
        for class_id in range(1, len(model.class_names)):
            components, _ = ndimage.label(labels == class_id)
            sizes = np.bincount(components.ravel())
            remove = np.flatnonzero(sizes < min_component_pixels)
            remove = remove[remove != 0]
            if remove.size:
                labels[np.isin(components, remove)] = 0

        findings = []
        for class_id, name in enumerate(model.class_names[1:], 1):
            mask = labels == class_id
            if not mask.any():
                continue
            components, _ = ndimage.label(mask)
            zones = []
            for index, slc in enumerate(ndimage.find_objects(components), 1):
                if slc is None:
                    continue
                zone_mask = components[slc] == index
                pixels = int(zone_mask.sum())
                if pixels < min_component_pixels:
                    continue
                y0, x0 = slc[0].start, slc[1].start
                y1, x1 = slc[0].stop, slc[1].stop
                zones.append({"area_percent": round(pixels / labels.size * 100, 3),
                              "bounds_percent": [round(x0 / labels.shape[1] * 100, 1),
                                                 round(y0 / labels.shape[0] * 100, 1),
                                                 round(x1 / labels.shape[1] * 100, 1),
                                                 round(y1 / labels.shape[0] * 100, 1)]})
            mean_conf = float(probabilities[class_id][mask].mean())
            findings.append({"class_id": class_id, "class_value": model.class_values[class_id - 1], "class_name": name,
                             "area_percent": round(float(mask.mean() * 100), 3),
                             "zone_count": len(zones), "mean_confidence": round(mean_conf, 4),
                             "zones": sorted(zones, key=lambda item: item["area_percent"], reverse=True)[:8],
                             "relative_ir_contrast": round(float(ir[mask].mean() - ir[~mask].mean()), 4)
                             if (~mask).any() else 0.0})

        any_mask = labels > 0
        class_confidence = np.max(probabilities[1:], axis=0) if len(model.class_names) > 1 else np.zeros_like(ir)
        amap_ir = np.where(any_mask, class_confidence, probabilities[0]).astype(np.float32)
        amap_rgb = np.max(probabilities[1:], axis=0).astype(np.float32)
        mask_ir = any_mask
        mask_rgb = amap_rgb >= self.settings.pixel_threshold
        metrics = build_metrics(ir, amap_ir, amap_rgb, mask_ir, mask_rgb,
                                self.settings.pixel_threshold, self.settings.pixel_threshold,
                                min_zone_px=self.settings.min_zone_px)
        panel = self.renderer.render_multiclass(sample_id, rgb, ir, labels, model.class_names)
        return AnalysisResult.create(sample_id=sample_id, amap_ir=amap_ir, amap_rgb=amap_rgb,
                                     mask_ir=mask_ir, mask_rgb=mask_rgb, quant_metrics=metrics,
                                     panel_png_bytes=panel, class_findings=findings, analysis_kind="multiclass")

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from thermal_audit.config import Settings
from thermal_audit.detectors.base import build_metrics, region_mask
from thermal_audit.domain.interfaces import BaseDetector
from thermal_audit.domain.models import AnalysisResult
from thermal_audit.preprocessing.image_loader import load_image_pair
from thermal_audit.visualization.panel_renderer import PanelRenderer


class SupervisedPtDetector(BaseDetector):
    def __init__(self, settings: Settings, model: nn.Module | None = None, weights_path: Path | None = None,
                 checkpoint: object | None = None):
        self.settings = settings
        self.device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if settings.device == "auto" else settings.device)
        self.weights_path = weights_path or settings.supervised_weights_path
        self.model = model if model is not None else (self._build_model_from_checkpoint(checkpoint) if checkpoint is not None else self._load_model(self.weights_path))
        self.input_protocol = getattr(self.model, "input_protocol", None)
        self.ir_preprocess_config = getattr(self.model, "input_config", None)
        protocol_code = getattr(self.model, "protocol_code", None)
        if torch.is_tensor(protocol_code) and int(protocol_code.item()) == 1:
            from thermal_audit.detectors.supervised_late_arch import InferenceConfig
            norm_names = ("minmax_frame", "zscore_frame", "percentile_1_99", "bg_subtract")
            norm_code = int(self.model.ir_norm_code.item())
            self.ir_preprocess_config = InferenceConfig(
                img_size=int(self.model.img_size.item()),
                ir_norm=norm_names[norm_code],
                ir_bg_sigma=float(self.model.ir_bg_sigma.item()),
            )
            self.input_protocol = "rgb_imagenet_ir_training_norm"
        self.model.to(self.device).eval()
        self.renderer = PanelRenderer()

    def _build_model_from_checkpoint(self, ckpt: dict) -> nn.Module:
        model = ckpt.get("model") if isinstance(ckpt, dict) else None
        state = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt)) if isinstance(ckpt, dict) else ckpt
        if isinstance(model, nn.Module):
            return model
        if isinstance(ckpt, dict) and isinstance(ckpt.get("model_instance"), nn.Module):
            return ckpt["model_instance"]
        if isinstance(state, dict):
            model_kind = str(ckpt.get("model", "unknown"))
            fusion = str(ckpt.get("fusion", "unknown"))
            if model_kind == "supervised" and fusion == "late":
                from thermal_audit.detectors.supervised_late_arch import load_late_fusion_model
                return load_late_fusion_model(ckpt)
        raise ValueError("Чекпоінт містить лише state_dict. Підключіть клас архітектури моделі у _build_model_from_checkpoint().")

    def _load_model(self, path: Path) -> nn.Module:
        if not path.exists():
            raise FileNotFoundError(f"Не знайдено ваги supervised моделі: {path}")
        try:
            scripted = torch.jit.load(str(path), map_location=self.device)
            return scripted.eval()
        except Exception:
            pass
        try:
            ckpt = torch.load(path, map_location=self.device, weights_only=False)
        except Exception as exc:
            raise ValueError(f"Не вдалося прочитати файл ваг '{path}': {exc}") from exc
        model = ckpt if isinstance(ckpt, nn.Module) else self._build_model_from_checkpoint(ckpt)
        if not isinstance(model, nn.Module):
            raise TypeError("Файл ваг має містити torch.nn.Module або сумісний checkpoint.")
        return model.eval()

    def _forward(self, rgb: torch.Tensor, ir: torch.Tensor):
        attempts = (
            lambda: self.model(torch.cat([rgb, ir], dim=1)),
            lambda: self.model(rgb, ir),
            lambda: self.model(rgb),
            lambda: self.model(ir),
        )
        errors = []
        for call in attempts:
            try:
                output = call()
                break
            except (TypeError, RuntimeError, ValueError) as exc:
                errors.append(str(exc))
        else:
            raise ValueError("Модель не приймає RGB+IR, окремі RGB/IR або одиночне RGB/IR зображення. " + (errors[-1] if errors else ""))
        if isinstance(output, dict):
            if "amap_ir" in output and "amap_rgb" in output:
                return self._normalize_map(output["amap_ir"], rgb), self._normalize_map(output["amap_rgb"], rgb)
            output = next((output[key] for key in ("amap", "anomaly_map", "logits", "out", "pred", "prediction") if key in output),
                          next((value for value in output.values() if torch.is_tensor(value)), None))
        if isinstance(output, (tuple, list)) and len(output) == 2:
            return self._normalize_map(output[0], rgb), self._normalize_map(output[1], rgb)
        if isinstance(output, (tuple, list)): output = output[0]
        return self._normalize_map(output, rgb), self._normalize_map(output, rgb)

    def _normalize_map(self, output, input_tensor):
        if not torch.is_tensor(output): raise ValueError("Модель повинна повертати тензор карти дефектів.")
        if output.ndim == 1: output = output.unsqueeze(0)
        if output.ndim == 2:
            if tuple(output.shape) == tuple(input_tensor.shape[-2:]):
                output = output[None, None]
            else:
                # Classification logits/probabilities become a constant anomaly map.
                output = output.max(dim=1, keepdim=True).values[:, :, None, None]
        elif output.ndim == 3:
            output = output.unsqueeze(1) if output.shape[0] == input_tensor.shape[0] else output.unsqueeze(0)
        if output.shape[1] > 1: output = output.softmax(1)[:, -1:]
        elif output.min() < 0 or output.max() > 1: output = output.sigmoid()
        return F.interpolate(output.float(), size=input_tensor.shape[-2:], mode="bilinear", align_corners=False)[0, 0].cpu().numpy()

    def predict(self, rgb_bytes: bytes, ir_bytes: bytes, sample_id: str) -> AnalysisResult:
        if self.input_protocol == "rgb_imagenet_ir_training_norm":
            from thermal_audit.detectors.supervised_late_arch import load_late_fusion_pair
            size=(self.ir_preprocess_config.img_size,self.ir_preprocess_config.img_size)
            rgb, ir, rgb_net, ir_net = load_late_fusion_pair(rgb_bytes, ir_bytes, size, self.ir_preprocess_config)
            rgb_t = torch.from_numpy(rgb_net).permute(2,0,1).unsqueeze(0).to(self.device)
            ir_t = torch.from_numpy(ir_net).unsqueeze(0).unsqueeze(0).to(self.device)
        else:
            rgb, ir = load_image_pair(rgb_bytes, ir_bytes, self.settings.img_size)
            mean=np.array([.485,.456,.406],dtype=np.float32); std=np.array([.229,.224,.225],dtype=np.float32)
            rgb_t=torch.from_numpy((rgb-mean)/std).permute(2,0,1).unsqueeze(0).to(self.device)
            ir_t=torch.from_numpy((np.repeat(ir[...,None],3,2)-mean)/std).permute(2,0,1).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            amap_ir,amap_rgb=self._forward(rgb_t,ir_t)
        threshold=self.settings.pixel_threshold
        mask_ir,_=region_mask(amap_ir,threshold,self.settings.min_zone_px); mask_rgb,_=region_mask(amap_rgb,threshold,self.settings.min_zone_px)
        metrics=build_metrics(ir,amap_ir,amap_rgb,mask_ir,mask_rgb,threshold,threshold,min_zone_px=self.settings.min_zone_px)
        panel=self.renderer.render(sample_id,rgb,ir,amap_ir,mask_ir,amap_rgb,mask_rgb,metrics.thermal_defect_area_percent,metrics.visual_defect_area_percent,threshold,threshold)
        return AnalysisResult.create(sample_id=sample_id,amap_ir=amap_ir,amap_rgb=amap_rgb,mask_ir=mask_ir,mask_rgb=mask_rgb,quant_metrics=metrics,panel_png_bytes=panel)

"""Inference architecture matching the supervised late-fusion training script."""
from dataclasses import dataclass, fields
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage

from thermal_audit.domain.class_names import display_class_name

SEG_WIDTHS = (16, 64, 64, 128, 256, 512)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass
class InferenceConfig:
    img_size: int = 256
    ir_norm: str = "minmax_frame"
    ir_bg_sigma: float = 15.0
    smooth_sigma_supervised: float = 1.0
    supervised_encoder: str = "resnet34"


def _resnet(name: str) -> nn.Module:
    import torchvision
    return torchvision.models.get_model(name, weights=None)


class SegEncoder(nn.Module):
    def __init__(self, name: str, channels: int):
        super().__init__()
        net = _resnet(name)
        self.expand = channels == 1
        self.full = nn.Sequential(
            nn.Conv2d(channels, SEG_WIDTHS[0], 3, 1, 1, bias=False),
            nn.BatchNorm2d(SEG_WIDTHS[0]),
            nn.ReLU(inplace=True),
        )
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu)
        self.pool = net.maxpool
        self.layers = nn.ModuleList([net.layer1, net.layer2, net.layer3, net.layer4])

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        full = self.full(x)
        if self.expand:
            x = x.repeat(1, 3, 1, 1)
        first = self.stem(x)
        features = [full, first]
        y = self.pool(first)
        for layer in self.layers:
            y = layer(y)
            features.append(y)
        return features


class DecoderBlock(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch + skip_ch, out_ch, 3, 1, 1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.block(torch.cat([x, skip], dim=1))


class MultiClassSegmentationNet(nn.Module):
    """State-dict-compatible branch from experiment2/facade_multiclass_supervised_late.py."""

    def __init__(self, name: str, channels: int, classes: int):
        super().__init__()
        net = _resnet(name)
        self.expand = channels == 1
        self.full = nn.Sequential(nn.Conv2d(channels, SEG_WIDTHS[0], 3, 1, 1, bias=False),
                                  nn.BatchNorm2d(SEG_WIDTHS[0]), nn.ReLU(inplace=True))
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu)
        self.pool = net.maxpool
        self.layers = nn.ModuleList([net.layer1, net.layer2, net.layer3, net.layer4])
        ins, skips, outs = (512, 256, 128, 64, 32), (256, 128, 64, 64, 16), (256, 128, 64, 32, 16)
        self.decoders = nn.ModuleList([DecoderBlock(a, b, c) for a, b, c in zip(ins, skips, outs)])
        self.head = nn.Conv2d(outs[-1], classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        full = self.full(x)
        first = self.stem(x.repeat(1, 3, 1, 1) if self.expand else x)
        features = [full, first]
        y = self.pool(first)
        for layer in self.layers:
            y = layer(y)
            features.append(y)
        y = features[-1]
        for block, skip in zip(self.decoders, features[-2::-1]):
            y = block(y, skip)
        return self.head(y)


class MultiClassLateFusion(nn.Module):
    """Two class-segmentation branches with the experiment's saved late-fusion rule."""

    def __init__(self, checkpoint: dict):
        super().__init__()
        config = checkpoint.get("config", {})
        encoder = str(config.get("encoder", "resnet34"))
        names = checkpoint.get("class_names")
        if not isinstance(names, (list, tuple)) or len(names) < 3:
            raise ValueError("Multi-class checkpoint має містити class_names: background + щонайменше 2 класи.")
        self.class_names = [str(name) for name in names]
        self.class_values = [int(value) for value in checkpoint.get("class_values", range(1, len(names)))]
        if len(self.class_values) != len(self.class_names) - 1:
            raise ValueError("Кількість class_values не відповідає class_names.")
        self.class_names = [display_class_name(name, value) for name, value in zip(self.class_names, [0, *self.class_values])]
        self.img_size = int(config.get("img_size", 256))
        self.min_class_pixels = int(config.get("min_class_pixels", 16))
        self.ir_norm = str(config.get("ir_norm", "minmax_frame"))
        self.ir_bg_sigma = float(config.get("ir_bg_sigma", 15.0))
        self.smooth_sigma = float(config.get("smooth_sigma", 1.0))
        self.method = str(checkpoint.get("method", "mean"))
        self.weight = float(checkpoint.get("weight", 0.5))
        calibration = checkpoint.get("calibration")
        self.calibration = None
        if calibration is not None:
            if not isinstance(calibration, dict) or calibration.get("type") != "convex_multinomial_logit":
                raise ValueError("Невідомий формат калібратора злиття у checkpoint.")
            bias = torch.as_tensor(calibration.get("bias", []), dtype=torch.float32)
            rgb_slopes = torch.as_tensor(calibration.get("rgb_slopes", []), dtype=torch.float32)
            ir_slopes = torch.as_tensor(calibration.get("ir_slopes", []), dtype=torch.float32)
            if bias.numel() != len(names) or any(value.numel() not in (1, len(names)) for value in (rgb_slopes, ir_slopes)):
                raise ValueError("Розмір калібратора не збігається з кількістю класів.")
            if not torch.isfinite(bias).all() or not torch.isfinite(rgb_slopes).all() or not torch.isfinite(ir_slopes).all():
                raise ValueError("Калібратор містить NaN або нескінченні значення.")
            if (rgb_slopes < 0).any() or (ir_slopes < 0).any():
                raise ValueError("Калібратор має від'ємні коефіцієнти гілок.")
            self.register_buffer("calibration_bias", bias)
            self.register_buffer("calibration_rgb_slopes", rgb_slopes.view(1, -1, 1, 1))
            self.register_buffer("calibration_ir_slopes", ir_slopes.view(1, -1, 1, 1))
            self.calibration = True
        if self.method not in ("max", "mean", "convex_calibrated"):
            raise ValueError(f"Непідтримуване late-fusion правило: {self.method}")
        if self.method == "convex_calibrated" and not self.calibration:
            raise ValueError("Checkpoint позначено convex_calibrated, але його коефіцієнти калібрування відсутні.")
        state = checkpoint.get("state_dicts")
        if not isinstance(state, dict) or not all(key in state for key in ("rgb", "ir")):
            raise ValueError("Multi-class checkpoint має містити state_dicts['rgb'] та state_dicts['ir'].")
        self.rgb_model = MultiClassSegmentationNet(encoder, 3, len(names))
        self.ir_model = MultiClassSegmentationNet(encoder, 1, len(names))
        try:
            self.rgb_model.load_state_dict(state["rgb"], strict=True)
            self.ir_model.load_state_dict(state["ir"], strict=True)
        except RuntimeError as exc:
            raise ValueError(f"Ваги не відповідають multi-class supervised late архітектурі: {exc}") from exc

    def probabilities(self, rgb: torch.Tensor, ir: torch.Tensor) -> torch.Tensor:
        if self.calibration:
            rgb_logits = self.rgb_model(rgb).float()
            ir_logits = self.ir_model(ir).float()
            fused_logits = (self.calibration_bias.view(1, -1, 1, 1)
                            + self.calibration_rgb_slopes * rgb_logits
                            + self.calibration_ir_slopes * ir_logits)
            probabilities = fused_logits.softmax(1)
            return _smooth_classes(probabilities, self.smooth_sigma)
        rgb_prob = _smooth_classes(self.rgb_model(rgb).float().softmax(1), self.smooth_sigma)
        ir_prob = _smooth_classes(self.ir_model(ir).float().softmax(1), self.smooth_sigma)
        if self.method == "max":
            fused = torch.maximum(rgb_prob, ir_prob)
            return fused / fused.sum(dim=1, keepdim=True).clamp_min(1e-8)
        return self.weight * rgb_prob + (1.0 - self.weight) * ir_prob


class SegmentationNet(nn.Module):
    def __init__(self, name: str, branch_channels: list[int]):
        super().__init__()
        self.branch_channels = list(branch_channels)
        self.encoders = nn.ModuleList([SegEncoder(name, c) for c in self.branch_channels])
        count = len(branch_channels)
        self.mixers = nn.ModuleList([nn.Conv2d(w * count, w, 1) for w in SEG_WIDTHS]) if count > 1 else None
        ins, skips, outs = (512, 256, 128, 64, 32), (256, 128, 64, 64, 16), (256, 128, 64, 32, 16)
        self.decoders = nn.ModuleList([DecoderBlock(a, b, c) for a, b, c in zip(ins, skips, outs)])
        self.head = nn.Conv2d(outs[-1], 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        parts = x.split(self.branch_channels, dim=1)
        features = [encoder(part) for encoder, part in zip(self.encoders, parts)]
        levels = [torch.cat([branch[i] for branch in features], dim=1) for i in range(len(SEG_WIDTHS))]
        if self.mixers is not None:
            levels = [mixer(level) for mixer, level in zip(self.mixers, levels)]
        y = levels[-1]
        for block, skip in zip(self.decoders, levels[-2::-1]):
            y = block(y, skip)
        return self.head(y)


class SupervisedBranch(nn.Module):
    def __init__(self, encoder: str, modality: str, channels: int):
        super().__init__()
        self.modality = modality
        self.network = SegmentationNet(encoder, [channels])

    def anomaly_map(self, rgb: torch.Tensor, ir: torch.Tensor) -> torch.Tensor:
        x = rgb if self.modality == "rgb" else ir
        return self.network(x).float().squeeze(1)


class SupervisedLateFusion(nn.Module):
    def __init__(self, config: InferenceConfig):
        super().__init__()
        self.sigma = config.smooth_sigma_supervised
        self.parts = nn.ModuleList([
            SupervisedBranch(config.supervised_encoder, "rgb", 3),
            SupervisedBranch(config.supervised_encoder, "ir", 1),
        ])
        self.statistics: list[tuple[float, float]] = [(0.0, 1.0), (0.0, 1.0)]
        self.method = "max"
        self.weight = 0.5


def _smooth(maps: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma <= 0:
        return maps.float()
    radius = int(3 * sigma + 0.5)
    coords = torch.arange(-radius, radius + 1, device=maps.device, dtype=torch.float32)
    kernel = torch.exp(-(coords**2) / (2 * sigma**2))
    kernel = kernel / kernel.sum()
    value = F.pad(maps.float().unsqueeze(1), [radius] * 4, mode="reflect")
    value = F.conv2d(value, kernel.view(1, 1, 1, -1))
    return F.conv2d(value, kernel.view(1, 1, -1, 1)).squeeze(1)


def _smooth_classes(probabilities: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma <= 0:
        return probabilities.float()
    radius = int(3 * sigma + .5)
    coords = torch.arange(-radius, radius + 1, device=probabilities.device, dtype=torch.float32)
    kernel = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    kernel = kernel / kernel.sum()
    channels = probabilities.size(1)
    value = F.pad(probabilities.float(), [radius] * 4, mode="reflect")
    value = F.conv2d(value, kernel.view(1, 1, 1, -1).repeat(channels, 1, 1, 1), groups=channels)
    return F.conv2d(value, kernel.view(1, 1, -1, 1).repeat(channels, 1, 1, 1), groups=channels)


class LateFusionInference(nn.Module):
    """Produces the fused thermal map and the independent RGB map."""
    def __init__(self, model: SupervisedLateFusion):
        super().__init__()
        self.model = model
        self.input_protocol = "rgb_imagenet_ir_training_norm"
        self.input_config = InferenceConfig()
        self.threshold = 0.0

    def forward(self, rgb: torch.Tensor, ir: torch.Tensor) -> dict[str, torch.Tensor]:
        rgb_raw = self.model.parts[0].anomaly_map(rgb, ir)
        ir_raw = self.model.parts[1].anomaly_map(rgb, ir)
        rgb_mean, rgb_std = self.model.statistics[0]
        ir_mean, ir_std = self.model.statistics[1]
        rgb_map = (rgb_raw - rgb_mean) / max(rgb_std, 1e-8)
        ir_map = (ir_raw - ir_mean) / max(ir_std, 1e-8)
        if self.model.method == "max":
            fused = torch.maximum(rgb_map, ir_map)
        else:
            fused = self.model.weight * rgb_map + (1.0 - self.model.weight) * ir_map
        fused = _smooth(fused, self.model.sigma)
        rgb_map = _smooth(rgb_map, self.model.sigma)
        return {"amap_ir": torch.sigmoid(fused - self.threshold), "amap_rgb": torch.sigmoid(rgb_map)}


class TorchScriptBundle(nn.Module):
    """Self-contained architecture artifact; preprocessing remains in the API adapter."""
    def __init__(self, inference: LateFusionInference, config: InferenceConfig):
        super().__init__()
        self.inference = inference
        self.register_buffer("protocol_code", torch.tensor(1, dtype=torch.int32))
        self.register_buffer("ir_norm_code", torch.tensor({"minmax_frame": 0, "zscore_frame": 1, "percentile_1_99": 2, "bg_subtract": 3}[config.ir_norm], dtype=torch.int32))
        self.register_buffer("ir_bg_sigma", torch.tensor(config.ir_bg_sigma, dtype=torch.float32))
        self.register_buffer("img_size", torch.tensor(config.img_size, dtype=torch.int32))

    def forward(self, rgb: torch.Tensor, ir: torch.Tensor) -> dict[str, torch.Tensor]:
        return self.inference(rgb, ir)


def build_late_fusion_checkpoint(checkpoint: dict) -> tuple[LateFusionInference, InferenceConfig]:
    raw_config = checkpoint.get("config", checkpoint.get("hyperparameters", {}))
    if not isinstance(raw_config, dict):
        raw_config = {}
    allowed = {field.name for field in fields(InferenceConfig)}
    config = InferenceConfig(**{key: value for key, value in raw_config.items() if key in allowed})
    model = SupervisedLateFusion(config)
    state = checkpoint.get("state_dict", checkpoint.get("model_state_dict"))
    if not isinstance(state, dict):
        raise ValueError("Supervised late-fusion checkpoint не має state_dict.")
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as exc:
        raise ValueError(f"Ваги не відповідають архітектурі supervised late-fusion: {exc}") from exc
    stats = checkpoint.get("statistics", [(0.0, 1.0), (0.0, 1.0)])
    if len(stats) != 2:
        raise ValueError("Checkpoint має містити статистики нормалізації для RGB та IR.")
    model.statistics = [(float(mean), max(float(std), 1e-8)) for mean, std in stats]
    model.method = str(checkpoint.get("late_method", checkpoint.get("method", "max")))
    fusion_weight = next(
        (checkpoint[key] for key in ("late_rgb_weight", "late_weight", "weight") if checkpoint.get(key) is not None),
        0.5,
    )
    model.weight = float(fusion_weight)
    model.sigma = float(checkpoint.get("smooth_sigma", config.smooth_sigma_supervised))
    model.eval()
    inference = LateFusionInference(model).eval()
    inference.input_config = config
    threshold = checkpoint.get("threshold")
    if threshold is not None:
        inference.threshold = float(threshold)
    return inference, config


def load_late_fusion_model(checkpoint: dict) -> LateFusionInference:
    model, config = build_late_fusion_checkpoint(checkpoint)
    model.input_config = config
    return model


def load_late_fusion_pair(rgb_bytes: bytes, ir_bytes: bytes, size: tuple[int, int], config: InferenceConfig):
    target_size = (size[1], size[0])
    with Image.open(BytesIO(rgb_bytes)) as image:
        rgb = np.asarray(image.convert("RGB").resize(target_size, Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    with Image.open(BytesIO(ir_bytes)) as image:
        if image.mode.startswith("I;16"):
            ir_raw = np.asarray(image, dtype=np.float32) / 65535.0
        elif image.mode in ("I", "F"):
            ir_raw = np.asarray(image, dtype=np.float32)
            peak = float(ir_raw.max())
            scale = 65535.0 if peak > 255 else 255.0 if peak > 1 else 1.0
            ir_raw = ir_raw / scale
        else:
            ir_raw = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
    with Image.fromarray(ir_raw.astype(np.float32), mode="F") as image:
        ir = np.asarray(image.resize(target_size, Image.Resampling.BILINEAR), dtype=np.float32)
    ir_display = np.clip(ir, 0.0, 1.0).astype(np.float32)
    if config.ir_norm == "minmax_frame":
        low, high = float(ir.min()), float(ir.max())
        ir = (ir - low) / (high - low) * 2.0 - 1.0 if high - low > 1e-8 else np.zeros_like(ir)
    elif config.ir_norm == "zscore_frame":
        ir = np.clip((ir - ir.mean()) / (ir.std() + 1e-6), -5.0, 5.0)
    elif config.ir_norm == "percentile_1_99":
        low, high = np.percentile(ir, [1.0, 99.0])
        ir = (np.clip(ir, low, high) - low) / max(1e-6, float(high - low)) * 2.0 - 1.0
    elif config.ir_norm == "bg_subtract":
        residual = ir - ndimage.gaussian_filter(ir, sigma=config.ir_bg_sigma)
        ir = np.clip(residual / (residual.std() + 1e-6), -5.0, 5.0)
    else:
        raise ValueError(f"Unknown IR normalization in checkpoint: {config.ir_norm}")
    rgb_display = rgb.astype(np.float32)
    rgb_net = ((rgb - IMAGENET_MEAN) / IMAGENET_STD).astype(np.float32)
    return rgb_display, ir_display, rgb_net, ir.astype(np.float32)


def export_torchscript(checkpoint_path: str | Path, output_path: str | Path) -> Path:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict) or checkpoint.get("model") != "supervised" or checkpoint.get("fusion") != "late":
        raise ValueError("Expected a supervised late-fusion checkpoint.")
    inference, config = build_late_fusion_checkpoint(checkpoint)
    del inference.input_protocol
    del inference.input_config
    bundle = TorchScriptBundle(inference, config).eval()
    h = w = config.img_size
    rgb = torch.zeros(1, 3, h, w)
    ir = torch.zeros(1, 1, h, w)
    traced = torch.jit.trace(bundle, (rgb, ir), strict=False)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.jit.save(traced, str(output))
    return output


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Export a supervised late-fusion checkpoint to a self-contained TorchScript file")
    parser.add_argument("checkpoint", help="Input .pt checkpoint")
    parser.add_argument("output", help="Output TorchScript .pt file")
    args = parser.parse_args()
    print(export_torchscript(args.checkpoint, args.output))

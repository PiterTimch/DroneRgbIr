#!/usr/bin/env python3
"""Run the CSALF supervised late-fusion study for five trained RGB/IR seeds.

The script downloads/locates the paired dataset, evaluates L0-L3 for the five
saved checkpoints, tunes calibration and fusion only on validation, and writes
CSV/JSON/Markdown/PDF reports with plots and example maps.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path


def ensure_dependencies():
    packages = {"numpy": "numpy", "scipy": "scipy", "PIL": "pillow", "matplotlib": "matplotlib",
                "torch": "torch", "torchvision": "torchvision", "gdown": "gdown", "fpdf": "fpdf2", "sklearn": "scikit-learn"}
    missing = [package for module, package in packages.items() if importlib.util.find_spec(module) is None]
    if missing:
        subprocess.check_call([sys.executable, "-m", "pip", "install", *missing])


ensure_dependencies()

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from fpdf import FPDF
from matplotlib import pyplot as plt
from PIL import Image
from scipy import ndimage, optimize
from scipy.stats import t as student_t
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from torch.utils.data import DataLoader, Dataset


SEEDS = (42, 43, 44, 45, 46)
DATA_URL = "https://drive.google.com/file/d/1niASqIOoUOD_B4eg6HBie5x9i9OVkAqA/view?usp=sharing"
EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights-dir", default="weights", help="Directory with seed42..seed46 .pt checkpoints")
    parser.add_argument("--data-dir", default="", help="Dataset root containing RGB, IR and Label folders")
    parser.add_argument("--source", default=DATA_URL, help="Google Drive URL or file ID for Dataset.zip")
    parser.add_argument("--output-dir", default="csalf_outputs")
    parser.add_argument("--work-dir", default=".")
    parser.add_argument("--img-size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--classes", type=int, nargs="+", default=[3], help="Defect class IDs in Label masks")
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--ir-outlier-frac", type=float, default=0.05)
    parser.add_argument("--resume", action="store_true", help="Reuse cached branch logits if available")
    return parser.parse_args()


def find_dataset_root(base: Path):
    base = Path(base)
    if not base.is_dir():
        return None
    for candidate in [base, *(p for p in base.rglob("*") if p.is_dir() and "__MACOSX" not in p.parts)]:
        if all((candidate / name).is_dir() for name in ("RGB", "IR", "Label")):
            return candidate
    return None


def obtain_dataset(args):
    if args.data_dir:
        root = find_dataset_root(Path(args.data_dir))
        if root is None:
            raise FileNotFoundError(f"RGB, IR, Label folders missing under {args.data_dir}")
        return root
    work = Path(args.work_dir).resolve()
    extract = work / "raw_dataset"
    archive = work / "Dataset.zip"
    if not find_dataset_root(extract):
        import gdown
        match = re.search(r"/d/([\w-]+)|[?&]id=([\w-]+)", args.source)
        file_id = (match.group(1) or match.group(2)) if match else args.source
        if not archive.is_file() or not zipfile.is_zipfile(archive):
            if gdown.download(id=file_id, output=str(archive), quiet=False) is None:
                raise RuntimeError("Google Drive download failed; verify Dataset.zip sharing permissions")
        if extract.exists():
            shutil.rmtree(extract)
        shutil.unpack_archive(str(archive), str(extract))
    root = find_dataset_root(extract)
    if root is None:
        raise FileNotFoundError(f"Expected RGB, IR, Label folders under {extract}")
    return root


def read_ir(path):
    with Image.open(path) as image:
        if image.mode.startswith("I;16"):
            return np.asarray(image, np.float32) / 65535.0
        if image.mode in ("I", "F"):
            array = np.asarray(image, np.float32)
            peak = float(array.max())
            return array / (65535.0 if peak > 255 else 255.0 if peak > 1 else 1.0)
        return np.asarray(image.convert("L"), np.float32) / 255.0


def normalize_ir(array, mode, bg_sigma=15.0):
    if mode == "minmax_frame":
        lo, hi = float(array.min()), float(array.max())
        return (array - lo) * (2.0 / (hi - lo)) - 1.0 if hi - lo > 1e-8 else np.zeros_like(array)
    if mode == "zscore_frame":
        return np.clip((array - array.mean()) / (array.std() + 1e-6), -5, 5)
    if mode == "percentile_1_99":
        lo, hi = np.percentile(array, [1, 99])
        return np.clip((np.clip(array, lo, hi) - lo) / max(1e-6, hi - lo) * 2 - 1, -5, 5)
    if mode == "bg_subtract":
        residual = array - ndimage.gaussian_filter(array, sigma=bg_sigma)
        return np.clip(residual / (residual.std() + 1e-6), -5, 5)
    raise ValueError(f"Unsupported IR preprocessing from checkpoint: {mode}")


def read_label(path, size):
    with Image.open(path) as image:
        if image.mode not in ("P", "L", "1", "I", "I;16"):
            raise ValueError(f"{path.name}: labels must be indexed/grayscale, found mode {image.mode}")
        return np.asarray(image.resize(size, Image.Resampling.NEAREST), dtype=np.uint8)


def index_folder(folder):
    return {p.stem: p for p in sorted(folder.iterdir()) if p.is_file() and p.suffix.lower() in EXTENSIONS and not p.name.startswith("._")}


def load_records(root, args, ir_mode):
    files = {name: index_folder(root / name) for name in ("RGB", "IR", "Label")}
    ids = sorted(set(files["RGB"]) & set(files["IR"]))
    if not ids:
        raise RuntimeError("No RGB/IR pairs sharing the same filename stem")
    size = (args.img_size, args.img_size)
    records = []
    for i, sample_id in enumerate(ids, 1):
        with Image.open(files["RGB"][sample_id]) as image:
            rgb = image.convert("RGB")
            rgb_u8 = np.asarray(rgb.resize(size, Image.Resampling.BILINEAR), dtype=np.uint8)
            gray = np.asarray(rgb.convert("L").resize((32, 32), Image.Resampling.BILINEAR), np.float32)
        raw = read_ir(files["IR"][sample_id])
        with Image.fromarray(raw.astype(np.float32), mode="F") as image:
            ir = np.asarray(image.resize(size, Image.Resampling.BILINEAR), np.float32)
        label_path = files["Label"].get(sample_id)
        label = read_label(label_path, size) if label_path else np.zeros(size, np.uint8)
        mask = np.isin(label, args.classes).astype(np.uint8)
        outlier = float((np.abs(raw - raw.mean()) / (raw.std() + 1e-8) > 3.0).mean())
        desc = gray - gray.mean()
        dhash = np.asarray(rgb.convert("L").resize((9, 8), Image.Resampling.BILINEAR), np.float32)
        records.append({"id": sample_id, "rgb": rgb_u8, "ir_raw": ir, "ir": normalize_ir(ir, ir_mode),
                        "mask": mask, "defective": bool(mask.any()), "excluded": outlier > args.ir_outlier_frac,
                        "dhash": (dhash[:, 1:] > dhash[:, :-1]).ravel().astype(np.uint8),
                        "descriptor": desc.ravel() / (np.linalg.norm(desc) + 1e-8)})
        if i % 100 == 0:
            print(f"  indexed {i}/{len(ids)} image pairs", flush=True)
    return records


def scene_groups(records, split_seed):
    """Union visually duplicate frames so adjacent views cannot leak between splits."""
    n = len(records)
    parent = list(range(n))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for i in range(n):
        a = records[i]
        for j in range(i):
            b = records[j]
            ham = int(np.count_nonzero(a["dhash"] != b["dhash"]))
            similarity = float(np.dot(a["descriptor"], b["descriptor"]))
            if ham <= 6 or similarity >= 0.92:
                x, y = find(i), find(j)
                if x != y:
                    parent[max(x, y)] = min(x, y)
    rng = np.random.default_rng(split_seed)
    groups = {}
    for idx, rec in enumerate(records):
        groups.setdefault(find(idx), []).append(idx)
    # Stable grouped split approximating 60/15/25 while balancing normal/defect counts.
    group_ids = list(groups)
    rng.shuffle(group_ids)
    group_ids.sort(key=lambda g: -len(groups[g]))
    target = {"train": 0.60, "val": 0.15, "test": 0.25}
    totals = np.array([sum(not records[i]["defective"] for i in range(n)), sum(records[i]["defective"] for i in range(n))], float)
    bins = {k: [] for k in target}
    counts = {k: np.zeros(2) for k in target}
    for group in group_ids:
        ids = groups[group]
        v = np.array([sum(not records[i]["defective"] for i in ids), sum(records[i]["defective"] for i in ids)], float)
        def cost(k):
            return float((((counts[k] + v) / np.maximum(totals, 1) - target[k]) ** 2).sum())
        chosen = min(target, key=cost)
        bins[chosen].extend(ids)
        counts[chosen] += v
    return bins


def make_splits(root, records, split_seed):
    eligible = [i for i, r in enumerate(records) if not r["excluded"]]
    if len({records[i]["defective"] for i in eligible}) < 2:
        raise RuntimeError("After IR outlier exclusion the dataset needs both normal and defective samples")
    groups = scene_groups(records, split_seed)
    group_of = {}
    for name, indices in groups.items():
        for idx in indices:
            group_of[idx] = name
    official = {}
    known = {records[i]["id"]: i for i in eligible}
    for name in ("train", "test"):
        path = root / f"{name}.txt"
        if not path.is_file():
            official = {}
            break
        ids = set()
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            ids.update(Path(token).stem for token in re.split(r"[\s,;]+", line.strip()) if token)
        official[name] = [known[s] for s in ids if s in known]
        if not official[name]:
            official = {}
            break
    if official and set(official["train"]) & set(official["test"]):
        official = {}
    if official:
        test_group_ids = {group_of[i] for i in official["test"]}
        test = official["test"]
        train_pool = [i for i in official["train"] if group_of[i] not in test_group_ids]
        if len({records[i]["defective"] for i in test}) < 2:
            official = {}
    if not official:
        bins = scene_groups(records, split_seed)
        train_pool, val, test = bins["train"], bins["val"], bins["test"]
    else:
        # Split official training scenes into train/validation groups with class balance.
        by_group = {}
        for i in train_pool:
            by_group.setdefault(group_of[i], []).append(i)
        rng = np.random.default_rng(split_seed)
        names = list(by_group)
        rng.shuffle(names)
        names.sort(key=lambda g: -len(by_group[g]))
        target_defects = max(1, round(0.2 * sum(records[i]["defective"] for i in train_pool)))
        val, train = [], []
        for group in names:
            ids = by_group[group]
            if sum(records[i]["defective"] for i in val) < target_defects:
                val.extend(ids)
            else:
                train.extend(ids)
        train_pool = train
    if official:
        train, val = train_pool, val
        split_source = "official train.txt/test.txt with grouped validation"
    else:
        train, split_source = train_pool, "visual scene groups, deterministic 60/15/25 split"
    if not train or not val or not test:
        raise RuntimeError(f"Empty split detected: train={len(train)} val={len(val)} test={len(test)}")
    group_sets = [{group_of[i] for i in part} for part in (train, val, test)]
    if any(group_sets[a] & group_sets[b] for a, b in ((0, 1), (0, 2), (1, 2))):
        # Official train/test may intentionally share visual groups; remove train/val conflicts to test.
        test_groups = group_sets[2]
        train = [i for i in train if group_of[i] not in test_groups]
        val = [i for i in val if group_of[i] not in test_groups]
    return {"train": train, "val": val, "test": test, "source": split_source,
            "excluded_ir_outliers": sum(r["excluded"] for r in records),
            "normal_max_frac": 0.0, "scene_groups": len(set(group_of.values()))}


class PairDataset(Dataset):
    def __init__(self, records, indices):
        self.records = records
        self.indices = list(indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        rec = self.records[self.indices[index]]
        rgb = (rec["rgb"].astype(np.float32) / 255.0 - MEAN) / STD
        return {"index": self.indices[index], "rgb": torch.from_numpy(rgb.transpose(2, 0, 1).copy()),
                "ir": torch.from_numpy(rec["ir"].copy()).unsqueeze(0), "mask": torch.from_numpy(rec["mask"].copy())}


SEG_WIDTHS = (16, 64, 64, 128, 256, 512)


class SegEncoder(nn.Module):
    def __init__(self, name, channels):
        super().__init__()
        from torchvision import models
        net = models.get_model(name, weights=None)
        self.expand = channels == 1
        self.full = nn.Sequential(nn.Conv2d(channels, 16, 3, 1, 1, bias=False), nn.BatchNorm2d(16), nn.ReLU(inplace=True))
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu)
        self.pool = net.maxpool
        self.layers = nn.ModuleList([net.layer1, net.layer2, net.layer3, net.layer4])

    def forward(self, x):
        full = self.full(x)
        if self.expand:
            x = x.repeat(1, 3, 1, 1)
        first = self.stem(x)
        features = [full, first]
        x = self.pool(first)
        for layer in self.layers:
            x = layer(x)
            features.append(x)
        return features


class DecoderBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(nn.Conv2d(in_ch + skip_ch, out_ch, 3, 1, 1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
                                   nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.block(torch.cat([x, skip], dim=1))


class SegmentationNet(nn.Module):
    def __init__(self, name, channels):
        super().__init__()
        self.branch_channels = list(channels)
        self.encoders = nn.ModuleList([SegEncoder(name, c) for c in channels])
        count = len(channels)
        self.mixers = nn.ModuleList([nn.Conv2d(w * count, w, 1) for w in SEG_WIDTHS]) if count > 1 else None
        ins, skips, outs = (512, 256, 128, 64, 32), (256, 128, 64, 64, 16), (256, 128, 64, 32, 16)
        self.decoders = nn.ModuleList([DecoderBlock(a, b, c) for a, b, c in zip(ins, skips, outs)])
        self.head = nn.Conv2d(16, 1, 1)

    def forward(self, x):
        parts = x.split(self.branch_channels, dim=1)
        features = [enc(part) for enc, part in zip(self.encoders, parts)]
        levels = [torch.cat([f[i] for f in features], dim=1) for i in range(len(SEG_WIDTHS))]
        if self.mixers is not None:
            levels = [m(level) for m, level in zip(self.mixers, levels)]
        y = levels[-1]
        for block, skip in zip(self.decoders, levels[-2::-1]):
            y = block(y, skip)
        return self.head(y)


class SupervisedBranch(nn.Module):
    def __init__(self, encoder, channels):
        super().__init__()
        self.network = SegmentationNet(encoder, [channels])


class SupervisedLateFusion(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.parts = nn.ModuleList([SupervisedBranch(encoder, 3), SupervisedBranch(encoder, 1)])


def find_checkpoint(weights_dir, seed):
    roots = [Path(weights_dir), Path("ex_weights"), Path("experiment/ex_weights")]
    for root in roots:
        if root.is_dir():
            found = sorted(root.glob(f"*seed{seed}_*.pt"))
            if len(found) == 1:
                return found[0]
            if len(found) > 1:
                raise RuntimeError(f"More than one checkpoint found for seed{seed} in {root}")
    raise FileNotFoundError(f"Missing *seed{seed}_*.pt under {weights_dir}, ./ex_weights or ./experiment/ex_weights")


def load_checkpoint(path):
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location="cpu")
    config = checkpoint.get("hyperparameters", checkpoint.get("config", {}))
    encoder = str(config.get("supervised_encoder", "resnet34"))
    if encoder not in ("resnet18", "resnet34"):
        raise ValueError(f"Unsupported encoder {encoder} in {path.name}")
    state = checkpoint.get("state_dict", checkpoint.get("model_state_dict"))
    if not isinstance(state, dict):
        raise ValueError(f"{path.name} has no state_dict")
    model = SupervisedLateFusion(encoder)
    model.load_state_dict(state, strict=True)
    model.eval().to(DEVICE)
    meta = {"encoder": encoder, "ir_norm": config.get("ir_norm", "minmax_frame"),
            "ir_bg_sigma": float(config.get("ir_bg_sigma", 15.0)), "img_size": int(config.get("img_size", 256)),
            "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "checkpoint_bytes": path.stat().st_size}
    return model, meta


@torch.inference_mode()
def infer_logits(model, records, indices, args):
    loader = DataLoader(PairDataset(records, indices), batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers, pin_memory=DEVICE.type == "cuda")
    output_rgb, output_ir = [], []
    model.eval()
    for batch in loader:
        rgb, ir = batch["rgb"].to(DEVICE), batch["ir"].to(DEVICE)
        z_rgb = model.parts[0].network(rgb).float().squeeze(1).cpu().numpy()
        z_ir = model.parts[1].network(ir).float().squeeze(1).cpu().numpy()
        output_rgb.append(z_rgb.astype(np.float16))
        output_ir.append(z_ir.astype(np.float16))
    return np.concatenate(output_rgb), np.concatenate(output_ir)


def cache_logits(seed, model, meta, records, args, cache_dir, resume):
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"seed{seed}_branch_logits.npz"
    ids_hash = hashlib.sha256("\n".join(r["id"] for r in records).encode()).hexdigest()
    if resume and path.is_file():
        saved = np.load(path, allow_pickle=False)
        if str(saved["ids_hash"].item()) == ids_hash and str(saved["checkpoint_hash"].item()) == meta["checkpoint_sha256"]:
            print(f"  using cached logits {path.name}", flush=True)
            return saved["rgb"], saved["ir"]
    print(f"  inferring seed {seed} on {DEVICE}", flush=True)
    indices = list(range(len(records)))
    rgb, ir = infer_logits(model, records, indices, args)
    np.savez_compressed(path, rgb=rgb, ir=ir, ids_hash=ids_hash, checkpoint_hash=meta["checkpoint_sha256"])
    return rgb, ir


def stable_sigmoid(values):
    return 1.0 / (1.0 + np.exp(-np.clip(values, -40.0, 40.0)))


def fit_temperature_bias(logits, masks, seed):
    """Fit Platt temperature and bias on validation pixels only."""
    z = np.asarray(logits, np.float32).ravel()
    y = np.asarray(masks, np.uint8).ravel()
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y), np.flatnonzero(y == 0)
    per_class = min(300_000, max(1, len(pos)), max(1, len(neg)))
    if not len(pos) or not len(neg):
        raise RuntimeError("Validation split needs both foreground and background pixels to fit calibration")
    chosen = np.r_[rng.choice(pos, per_class, replace=False), rng.choice(neg, per_class, replace=False)]
    z, y = z[chosen].astype(np.float64), y[chosen].astype(np.float64)
    def objective(params):
        temp = np.exp(params[0])
        q = (z + params[1]) / temp
        return float(np.mean(np.logaddexp(0.0, q) - y * q))
    result = optimize.minimize(objective, [0.0, 0.0], method="L-BFGS-B", bounds=[(-4, 4), (-40, 40)])
    return {"temperature": float(np.exp(result.x[0])), "bias": float(result.x[1]),
            "val_nll": float(result.fun), "optimizer_success": bool(result.success), "pixels_fit": int(len(y))}


def calibrate(logits, params):
    return stable_sigmoid((np.asarray(logits, np.float32) + params["bias"]) / params["temperature"]).astype(np.float32)


def average_precision(y, score):
    y = np.asarray(y).ravel().astype(bool)
    score = np.asarray(score).ravel()
    if not y.any() or y.all():
        return float("nan")
    return float(average_precision_score(y, score))


def choose_fusion_weight(first, second, masks, candidates=(0.25, 0.5, 0.75)):
    y = np.asarray(masks).ravel()
    first, second = np.asarray(first).ravel(), np.asarray(second).ravel()
    rows = [(average_precision(y, w * first + (1 - w) * second), w) for w in candidates]
    return max(rows, key=lambda row: (-np.inf if not np.isfinite(row[0]) else row[0]))[1]


def local_envelope(probability, radius):
    x = torch.from_numpy(np.ascontiguousarray(probability, dtype=np.float32)).unsqueeze(1)
    return F.max_pool2d(x, kernel_size=2 * radius + 1, stride=1, padding=radius).squeeze(1).numpy()


def ir_gradient(records, indices):
    images = np.stack([records[i]["ir_raw"] for i in indices]).astype(np.float32)
    gy = ndimage.sobel(images, axis=1)
    gx = ndimage.sobel(images, axis=2)
    magnitude = np.hypot(gx, gy)
    scale = np.percentile(magnitude, 95, axis=(1, 2), keepdims=True)
    return np.clip(magnitude / (scale + 1e-8), 0, 1).astype(np.float32)


def normalized_entropy(probability):
    p = np.clip(probability, 1e-6, 1 - 1e-6)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p)) / np.log(2.0)


def csalf(rgb_prob, ir_prob, gradient, params):
    support = local_envelope(ir_prob, params["radius"])
    aligned = (1 - params["lambda_align"]) * ir_prob + params["lambda_align"] * support
    phi = params["phi_min"] + (1 - params["phi_min"]) * gradient
    conf_rgb = np.clip(1 - normalized_entropy(rgb_prob), 0, 1) ** params["gamma"]
    conf_ir = np.clip(1 - normalized_entropy(ir_prob), 0, 1) ** params["gamma"]
    score_rgb = params["pi_rgb"] * conf_rgb
    score_ir = (1 - params["pi_rgb"]) * conf_ir * phi
    denom = score_rgb + score_ir + 1e-8
    weight_rgb = score_rgb / denom
    linear = weight_rgb * rgb_prob + (1 - weight_rgb) * aligned
    noisy_or = 1 - (1 - rgb_prob) ** params["eta_rgb"] * (1 - aligned) ** (params["eta_ir"] * phi)
    return ((1 - params["lambda_or"]) * linear + params["lambda_or"] * noisy_or).astype(np.float32)


def choose_threshold(probability, masks):
    y = np.asarray(masks).ravel().astype(bool)
    p = np.asarray(probability).ravel()
    candidates = np.unique(np.quantile(p, np.linspace(0, 1, 256)))
    best = (float("-inf"), 0.5)
    for threshold in candidates:
        predicted = p >= threshold
        tp = int(np.count_nonzero(predicted & y))
        fp = int(np.count_nonzero(predicted & ~y))
        fn = int(np.count_nonzero(~predicted & y))
        f1 = 2 * tp / max(1, 2 * tp + fp + fn)
        if f1 > best[0]:
            best = (f1, float(threshold))
    return best[1]


def score_csalf_params(rgb_val, ir_val, grad_val, masks_val, seed):
    """Validation-only, deterministic compact grid over the paper's adaptive terms."""
    rng = np.random.default_rng(seed)
    candidates = []
    for radius in (1, 2):
        for lambda_align in (0.5, 1.0):
            for phi_min in (0.2, 0.3, 0.5):
                for gamma in (0.5, 1.0):
                    for pi_rgb in (0.5, 0.65, 0.75):
                        for lambda_or in (0.0, 0.25, 0.5):
                            for eta_ir in (0.7, 1.0):
                                candidates.append({"radius": radius, "lambda_align": lambda_align, "phi_min": phi_min,
                                                   "gamma": gamma, "pi_rgb": pi_rgb, "lambda_or": lambda_or,
                                                   "eta_rgb": 1.0, "eta_ir": eta_ir})
    if len(candidates) > 48:
        candidates = [candidates[i] for i in sorted(rng.choice(len(candidates), 48, replace=False))]
    # Downsample spatially for parameter selection; final validation threshold uses full resolution.
    rgb_s, ir_s, grad_s, masks_s = (x[:, ::2, ::2] for x in (rgb_val, ir_val, grad_val, masks_val))
    best_score, best = -np.inf, None
    y = masks_s.ravel()
    for params in candidates:
        pred = csalf(rgb_s, ir_s, grad_s, params)
        value = average_precision(y, pred)
        if np.isfinite(value) and value > best_score:
            best_score, best = value, params
    if best is None:
        raise RuntimeError("CSALF validation parameter search produced no finite metric")
    return dict(best), float(best_score), len(candidates)


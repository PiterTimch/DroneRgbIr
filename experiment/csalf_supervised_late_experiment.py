#!/usr/bin/env python3
"""Run the CSALF supervised late-fusion study for five trained RGB/IR seeds.

The script downloads/locates the paired dataset, evaluates L0-L3 for the five
saved checkpoints, tunes calibration and fusion only on validation, and writes
CSV/JSON/Markdown/PDF reports with plots and example maps.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import importlib.util
import importlib.metadata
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
                "torch": "torch", "torchvision": "torchvision", "gdown": "gdown", "sklearn": "scikit-learn"}
    missing = [package for module, package in packages.items() if importlib.util.find_spec(module) is None]
    try:
        importlib.metadata.version("fpdf2")
    except importlib.metadata.PackageNotFoundError:
        pass
    if missing:
        subprocess.check_call([sys.executable, "-m", "pip", "install", *missing])
    try:
        importlib.metadata.version("fpdf2")
    except importlib.metadata.PackageNotFoundError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "--upgrade", "fpdf2"])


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
    parser.add_argument("--output-dir", default="", help="Defaults to experiment/csalf_outputs beside this script")
    parser.add_argument("--work-dir", default=".")
    parser.add_argument("--img-size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--classes", type=int, nargs="+", default=[3], help="Defect class IDs in Label masks")
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--ir-outlier-frac", type=float, default=0.05)
    parser.add_argument("--resume", action="store_true", help="Reuse cached branch logits if available")
    parser.add_argument("--reports-only", action="store_true",
                        help="Rebuild PDF/Markdown/plots/ZIP from saved metrics and maps; do not run inference or tuning")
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
        values = np.asarray(image.resize(size, Image.Resampling.NEAREST))
    if int(values.min()) < 0 or int(values.max()) > 255:
        raise ValueError(f"{path.name}: class IDs outside the supported 0..255 range")
    return values.astype(np.uint8)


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
    """Cluster visual duplicates, tightening thresholds if a cluster gets too large."""
    original_indices = [i for i, record in enumerate(records) if not record["excluded"]]
    active = [records[i] for i in original_indices]
    n = len(active)
    if not n:
        raise RuntimeError("All frames were excluded as IR outliers")
    bits = np.stack([record["dhash"] for record in active]).astype(np.float32)
    descriptors = np.stack([record["descriptor"] for record in active]).astype(np.float32)
    candidates = []
    for start in range(0, n, 1024):
        hamming = bits[start:start + 1024] @ (1.0 - bits).T + (1.0 - bits[start:start + 1024]) @ bits.T
        similarity = descriptors[start:start + 1024] @ descriptors.T
        rows, cols = np.nonzero((hamming <= 6) | (similarity >= 0.92))
        keep = rows + start < cols
        if np.any(keep):
            candidates.append(np.stack([rows[keep] + start, cols[keep], hamming[rows[keep], cols[keep]],
                                        similarity[rows[keep], cols[keep]]], axis=1))
    candidates = np.concatenate(candidates) if candidates else np.empty((0, 4), dtype=np.float32)
    limit = max(2, int(math.ceil(0.15 * n)))
    max_hamming, min_similarity = 6, 0.92
    while True:
        selected = candidates[(candidates[:, 2] <= max_hamming) | (candidates[:, 3] >= min_similarity)]
        parent = list(range(n))
        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        for first, second in selected[:, :2].astype(np.int64):
            a, b = find(int(first)), find(int(second))
            if a != b:
                parent[max(a, b)] = min(a, b)
        labels = [find(i) for i in range(n)]
        largest = max(np.bincount(labels))
        if largest <= limit or (max_hamming <= 2 and min_similarity >= 0.99):
            break
        max_hamming = max(2, max_hamming - 1)
        min_similarity = min(0.99, min_similarity + 0.01)
    groups = {}
    for idx, rec in enumerate(active):
        groups.setdefault(labels[idx], []).append(original_indices[idx])
    return groups


def assign_group_splits(pool, records, group_of, shares, split_seed):
    """Balance grouped splits jointly, rather than greedily filling one split at a time."""
    by_group = {}
    for idx in pool:
        by_group.setdefault(group_of[idx], []).append(idx)
    totals = np.array([sum(not records[i]["defective"] for i in pool),
                       sum(bool(records[i]["defective"]) for i in pool)], dtype=float)
    if len(by_group) < len(shares) or totals.min() < 1:
        return None
    parts = tuple(shares)
    targets = {name: np.maximum(np.asarray(shares[name], dtype=float) * totals, 1e-9) for name in parts}
    rng = np.random.default_rng(split_seed)
    names = sorted(by_group)
    rng.shuffle(names)
    names.sort(key=lambda name: -len(by_group[name]))
    best = None
    for attempt in range(200):
        order = list(names)
        if attempt:
            rng.shuffle(order)
        filled = {name: np.zeros(2, dtype=float) for name in parts}
        assignment = {}
        for group in order:
            members = by_group[group]
            counts = np.array([sum(not records[i]["defective"] for i in members),
                               sum(bool(records[i]["defective"]) for i in members)], dtype=float)
            def cost(part):
                after = filled[part] + counts
                change = ((after - targets[part]) / totals) ** 2 - ((filled[part] - targets[part]) / totals) ** 2
                return float(change.sum())
            chosen = min(parts, key=cost)
            assignment[group] = chosen
            filled[chosen] += counts
        valid = filled["train"][0] >= 2 and filled["train"][1] >= 1 and filled["val"].min() >= 1
        if "test" in parts:
            valid = valid and filled["test"].min() >= 1
        error = sum(float(np.abs((filled[name] - targets[name]) / totals).sum()) for name in parts)
        if valid and (best is None or error < best[0]):
            best = (error, assignment)
        if best is not None and attempt >= 20:
            break
    if best is None:
        return None
    return {name: [idx for group, members in by_group.items() if best[1][group] == name for idx in members]
            for name in parts}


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
    split = None
    if official:
        test = official["test"]
        if len({records[i]["defective"] for i in test}) == 2:
            test_groups = {group_of[i] for i in test}
            train_pool = [i for i in official["train"] if group_of[i] not in test_groups]
            split = assign_group_splits(train_pool, records, group_of,
                                        {"train": (0.8, 0.8), "val": (0.2, 0.2)}, split_seed)
            if split:
                train, val = split["train"], split["val"]
                split_source = "official train.txt/test.txt with scene-disjoint validation"
    if split is None:
        split = assign_group_splits(eligible, records, group_of,
                                    {"train": (0.6, 0.6), "val": (0.15, 0.15), "test": (0.25, 0.25)}, split_seed)
        if split is None:
            class_groups = {label: len({group_of[i] for i in eligible if records[i]["defective"] == label})
                            for label in (False, True)}
            raise RuntimeError("Could not form non-empty scene-disjoint train/validation/test splits with both classes. "
                               f"Eligible normal/defective frames: "
                               f"{sum(not records[i]['defective'] for i in eligible)}/"
                               f"{sum(records[i]['defective'] for i in eligible)}; groups by class: {class_groups}. "
                               "The dataset may have too few independent scenes; check --classes or use official train/test lists.")
        train, val, test = split["train"], split["val"], split["test"]
        split_source = "visual scene groups, jointly balanced 60/15/25 split"
    if not train or not val or not test:
        raise RuntimeError(f"Empty split detected: train={len(train)} val={len(val)} test={len(test)}")
    group_sets = [{group_of[i] for i in part} for part in (train, val, test)]
    for first, second in ((0, 1), (0, 2), (1, 2)):
        if group_sets[first] & group_sets[second]:
            raise RuntimeError("Internal error: visual scene groups overlap between train, validation and test")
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
    weights_dir = Path(weights_dir)
    script_dir = Path(__file__).resolve().parent
    roots = [weights_dir, script_dir / weights_dir, script_dir.parent / weights_dir,
             Path("ex_weights"), Path("experiment/ex_weights"), script_dir / "ex_weights"]
    seen = set()
    for root in roots:
        root = root.resolve()
        if root in seen:
            continue
        seen.add(root)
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


def inspect_checkpoint(path):
    """Read compact run metadata first, without keeping five networks in GPU RAM."""
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location="cpu")
    config = checkpoint.get("hyperparameters", checkpoint.get("config", {}))
    if not isinstance(checkpoint.get("state_dict", checkpoint.get("model_state_dict")), dict):
        raise ValueError(f"{path.name} has no state_dict")
    encoder = str(config.get("supervised_encoder", "resnet34"))
    if encoder not in ("resnet18", "resnet34"):
        raise ValueError(f"Unsupported encoder {encoder} in {path.name}")
    meta = {"encoder": encoder, "ir_norm": config.get("ir_norm", "minmax_frame"),
            "ir_bg_sigma": float(config.get("ir_bg_sigma", 15.0)),
            "img_size": int(config.get("img_size", 256)),
            "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "checkpoint_bytes": path.stat().st_size, "checkpoint_name": path.name}
    del checkpoint
    return meta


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
    if not y.any() or y.all():
        raise RuntimeError("Validation split needs both foreground and background pixels to fit calibration")
    # Uniform sampling preserves the validation class prevalence for NLL calibration.
    chosen = rng.choice(len(y), min(500_000, len(y)), replace=False)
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


def smooth_probability(maps, sigma=1.0):
    """Apply the document's final spatial smoothing independently per frame."""
    if sigma <= 0:
        return np.asarray(maps, np.float32)
    return ndimage.gaussian_filter(np.asarray(maps, np.float32), sigma=(0, sigma, sigma), mode="reflect")


def average_precision(y, score):
    y = np.asarray(y).ravel().astype(bool)
    score = np.asarray(score).ravel()
    if not y.any() or y.all():
        return float("nan")
    return float(average_precision_score(y, score))


def choose_fusion_weight(first, second, masks, candidates=(0.25, 0.5, 0.75)):
    y = np.asarray(masks).ravel()
    first, second = np.asarray(first), np.asarray(second)
    rows = [(average_precision(y, smooth_probability(w * first + (1 - w) * second)), w) for w in candidates]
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
    y_all = np.asarray(masks).ravel().astype(bool)
    p_all = np.asarray(probability).ravel()
    # A balanced random pixel subset gives a stable threshold without repeatedly
    # scanning the entire validation raster for hundreds of candidates.
    rng = np.random.default_rng(314159)
    positive, negative = np.flatnonzero(y_all), np.flatnonzero(~y_all)
    selected = rng.choice(len(y_all), min(250_000, len(y_all)), replace=False)
    y, p = y_all[selected], p_all[selected]
    candidates = np.unique(np.quantile(p, np.linspace(0, 1, 64)))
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
        pred = smooth_probability(csalf(rgb_s, ir_s, grad_s, params))
        value = average_precision(y, pred)
        if np.isfinite(value) and value > best_score:
            best_score, best = value, params
    if best is None:
        raise RuntimeError("CSALF validation parameter search produced no finite metric")
    return dict(best), float(best_score), len(candidates)


def au_pro(score_maps, masks, limit=0.05):
    negatives = np.sort(score_maps[masks == 0])
    components = []
    for score, mask in zip(score_maps, masks):
        labels, count = ndimage.label(mask)
        for component in range(1, count + 1):
            components.append(np.sort(score[labels == component]))
    if not len(negatives) or not components:
        return float("nan")
    quantiles = np.linspace(0, limit, 300)
    thresholds = np.unique(np.quantile(negatives, 1 - quantiles))
    thresholds = np.r_[np.inf, thresholds[::-1], -np.inf]
    fpr = np.array([(negatives >= th).mean() for th in thresholds])
    pro = np.zeros(len(thresholds), np.float64)
    for values in components:
        pro += np.array([(values >= th).mean() for th in thresholds])
    pro /= len(components)
    order = np.argsort(fpr)
    grid = np.linspace(0, limit, 301)
    curve = np.interp(grid, fpr[order], pro[order])
    # Manual trapezoidal integration works with NumPy 1.x and 2.x.
    return float(np.sum((curve[1:] + curve[:-1]) * np.diff(grid) * 0.5) / limit)


def evaluate_maps(probability, masks, threshold):
    y = np.asarray(masks).ravel().astype(bool)
    p = np.asarray(probability, np.float32).ravel()
    if y.any() and (~y).any():
        auroc = float(roc_auc_score(y, p))
        ap = float(average_precision_score(y, p))
        fpr, tpr, _ = roc_curve(y, p)
        recall_1 = float(np.interp(0.01, fpr, tpr))
        recall_5 = float(np.interp(0.05, fpr, tpr))
    else:
        auroc = ap = recall_1 = recall_5 = float("nan")
    predicted = p >= threshold
    tp = int(np.count_nonzero(predicted & y))
    fp = int(np.count_nonzero(predicted & ~y))
    fn = int(np.count_nonzero(~predicted & y))
    tn = len(y) - tp - fp - fn
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    image_truth = np.asarray(masks).reshape(len(masks), -1).any(axis=1)
    image_score = np.asarray(probability).reshape(len(masks), -1).max(axis=1)
    if image_truth.any() and (~image_truth).any():
        image_auroc = float(roc_auc_score(image_truth, image_score))
        image_ap = float(average_precision_score(image_truth, image_score))
    else:
        image_auroc = image_ap = float("nan")
    return {"image_auroc": image_auroc, "image_ap": image_ap, "pixel_auroc": auroc, "pixel_ap": ap,
            "pixel_f1_at_val_threshold": float(2 * tp / max(1, 2 * tp + fp + fn)),
            "pixel_precision": float(precision), "pixel_recall": float(recall),
            "pixel_iou": float(tp / max(1, tp + fp + fn)), "recall_at_fpr_01": recall_1,
            "recall_at_fpr_05": recall_5, "au_pro_05": au_pro(np.asarray(probability), np.asarray(masks))}


def tune_seed(seed, logits_rgb, logits_ir, indices, records, split, out):
    val_ids, test_ids = split["val"], split["test"]
    masks_val = np.stack([records[i]["mask"] for i in val_ids])
    masks_test = np.stack([records[i]["mask"] for i in test_ids])
    rgb_v_raw, ir_v_raw = logits_rgb[val_ids].astype(np.float32), logits_ir[val_ids].astype(np.float32)
    rgb_t_raw, ir_t_raw = logits_rgb[test_ids].astype(np.float32), logits_ir[test_ids].astype(np.float32)
    rgb_cal = fit_temperature_bias(rgb_v_raw, masks_val, seed * 2)
    ir_cal = fit_temperature_bias(ir_v_raw, masks_val, seed * 2 + 1)
    rgb_v, ir_v = calibrate(rgb_v_raw, rgb_cal), calibrate(ir_v_raw, ir_cal)
    rgb_t, ir_t = calibrate(rgb_t_raw, rgb_cal), calibrate(ir_t_raw, ir_cal)
    metrics, predictions, thresholds, details = {}, {}, {}, {"rgb_calibration": rgb_cal, "ir_calibration": ir_cal}

    # L0: global raw-logit late-fusion weights from the paper's fixed candidate set.
    w0 = choose_fusion_weight(rgb_v_raw, ir_v_raw, masks_val)
    p0_v = stable_sigmoid(smooth_probability(w0 * rgb_v_raw + (1 - w0) * ir_v_raw))
    p0_t = stable_sigmoid(smooth_probability(w0 * rgb_t_raw + (1 - w0) * ir_t_raw))
    thresholds["L0"] = choose_threshold(p0_v, masks_val)
    predictions["L0"] = p0_t
    details["L0"] = {"rgb_weight": w0}

    # L1: independently calibrated probability maps, then globally averaged.
    w1 = choose_fusion_weight(rgb_v, ir_v, masks_val)
    p1_v = smooth_probability(w1 * rgb_v + (1 - w1) * ir_v)
    p1_t = smooth_probability(w1 * rgb_t + (1 - w1) * ir_t)
    thresholds["L1"] = choose_threshold(p1_v, masks_val)
    predictions["L1"] = p1_t.astype(np.float32)
    details["L1"] = {"rgb_weight": w1}

    # L2: calibrated maps plus local maximum support to tolerate 1-2 px parallax.
    best_l2 = (-np.inf, None, None)
    for radius in (1, 2):
        support = local_envelope(ir_v, radius)
        for alignment in (0.5, 1.0):
            fused = smooth_probability(w1 * rgb_v + (1 - w1) * ((1 - alignment) * ir_v + alignment * support))
            score = average_precision(masks_val, fused)
            if score > best_l2[0]:
                best_l2 = (score, radius, alignment)
    _, radius, alignment = best_l2
    ir_v_align = (1 - alignment) * ir_v + alignment * local_envelope(ir_v, radius)
    ir_t_align = (1 - alignment) * ir_t + alignment * local_envelope(ir_t, radius)
    p2_v = smooth_probability(w1 * rgb_v + (1 - w1) * ir_v_align)
    p2_t = smooth_probability(w1 * rgb_t + (1 - w1) * ir_t_align)
    thresholds["L2"] = choose_threshold(p2_v, masks_val)
    predictions["L2"] = p2_t.astype(np.float32)
    details["L2"] = {"rgb_weight": w1, "radius_px": radius, "lambda_align": alignment, "validation_pixel_ap": float(best_l2[0])}

    # L3: confidence-adaptive spatial fusion; search only validation pixels.
    grad_v, grad_t = ir_gradient(records, val_ids), ir_gradient(records, test_ids)
    params, search_ap, candidate_count = score_csalf_params(rgb_v, ir_v, grad_v, masks_val, seed)
    p3_v = smooth_probability(csalf(rgb_v, ir_v, grad_v, params))
    p3_t = smooth_probability(csalf(rgb_t, ir_t, grad_t, params))
    thresholds["L3"] = choose_threshold(p3_v, masks_val)
    predictions["L3"] = p3_t
    details["L3"] = {**params, "validation_search_pixel_ap_downsampled": search_ap, "candidates_tested": candidate_count}

    for method, probability in predictions.items():
        metrics[method] = evaluate_maps(probability, masks_test, thresholds[method])
        metrics[method].update({"seed": seed, "method": method, "threshold_val": thresholds[method],
                                "val_pixel_ap": average_precision(masks_val, {"L0": p0_v, "L1": p1_v, "L2": p2_v, "L3": p3_v}[method])})
    # Keep only compact example data; full maps are held once for aggregate figures.
    details["split_counts"] = {"val": len(val_ids), "test": len(test_ids)}
    return metrics, predictions, details


def aggregate_metrics(rows):
    metrics = [k for k, value in rows[0].items() if isinstance(value, (int, float)) and k not in ("seed",)]
    result = []
    for method in ("L0", "L1", "L2", "L3"):
        selected = [r for r in rows if r["method"] == method]
        row = {"method": method, "n_seeds": len(selected)}
        for key in metrics:
            values = np.array([r[key] for r in selected], np.float64)
            values = values[np.isfinite(values)]
            mean = float(values.mean()) if len(values) else float("nan")
            half = float(student_t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / math.sqrt(len(values))) if len(values) > 1 else float("nan")
            row[f"{key}_mean"] = mean
            row[f"{key}_ci95_low"] = mean - half if np.isfinite(half) else mean
            row[f"{key}_ci95_high"] = mean + half if np.isfinite(half) else mean
        result.append(row)
    return result


def write_csv(path, rows):
    if not rows:
        return
    columns = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def read_csv_rows(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for key, value in list(row.items()):
            if key == "method":
                continue
            row[key] = int(value) if key in ("seed", "n_seeds") else float(value)
    return rows


def plot_metrics(aggregate, out):
    methods = [r["method"] for r in aggregate]
    figures = [("pixel_auroc", "Pixel AUROC"), ("pixel_ap", "Pixel Average Precision"),
               ("pixel_f1_at_val_threshold", "Pixel F1 at validation threshold"),
               ("au_pro_05", "AU-PRO (FPR ≤ 5%)")]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
    for ax, (metric, title) in zip(axes.flat, figures):
        means = np.array([r[f"{metric}_mean"] for r in aggregate])
        low = np.array([r[f"{metric}_ci95_low"] for r in aggregate])
        high = np.array([r[f"{metric}_ci95_high"] for r in aggregate])
        ax.bar(methods, means, color=["#8395a7", "#2e86de", "#10ac84", "#ee5253"])
        ax.errorbar(methods, means, yerr=[means - low, high - means], fmt="none", ecolor="#222", capsize=4)
        ax.set_title(title); ax.set_ylim(0, 1); ax.grid(axis="y", alpha=0.2)
    fig.suptitle("Supervised late fusion: five seeds, mean and 95% t interval")
    path = out / "metrics_comparison.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def plot_seed_metrics(rows, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for ax, metric in zip(axes, ("pixel_auroc", "pixel_ap")):
        for method in ("L0", "L1", "L2", "L3"):
            selected = sorted((r for r in rows if r["method"] == method), key=lambda r: r["seed"])
            ax.plot([r["seed"] for r in selected], [r[metric] for r in selected], marker="o", label=method)
        ax.set_title(metric.replace("_", " ").upper()); ax.set_xlabel("Seed"); ax.set_ylim(0, 1); ax.grid(alpha=0.25)
    axes[1].legend()
    path = out / "per_seed_metrics.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def plot_examples(records, test_ids, maps_by_method, out):
    # Pick a test frame with non-empty ground truth and median defect area.
    candidates = [i for i in test_ids if records[i]["mask"].any()]
    if not candidates:
        candidates = list(test_ids)
    idx = sorted(candidates, key=lambda i: records[i]["mask"].mean())[len(candidates) // 2]
    rec = records[idx]
    rgb = rec["rgb"].astype(np.float32) / 255
    ir = rec["ir_raw"]
    cols = ["Input RGB", "Input IR", "Ground truth", "L0", "L1", "L2", "L3 overlay"]
    fig, axes = plt.subplots(1, len(cols), figsize=(19, 3.4), constrained_layout=True)
    for ax, title in zip(axes, cols):
        ax.set_title(title); ax.axis("off")
    axes[0].imshow(rgb)
    axes[1].imshow(ir, cmap="inferno")
    axes[2].imshow(rec["mask"], cmap="gray", vmin=0, vmax=1)
    for ax, method in zip(axes[3:6], ("L0", "L1", "L2")):
        position = list(test_ids).index(idx)
        ax.imshow(maps_by_method[method][position], cmap="magma", vmin=0, vmax=1)
    position = list(test_ids).index(idx)
    axes[6].imshow(rgb)
    axes[6].imshow(maps_by_method["L3"][position], cmap="magma", alpha=0.5, vmin=0, vmax=1)
    path = out / "qualitative_example.png"
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return path, rec["id"]


def write_report_pdf(out, aggregate, comparison_plot, seed_plot, example_plot, conclusion, run_info):
    pdf = FPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=15)
    font_regular = next((p for p in (
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf"),
        Path("C:/Windows/Fonts/arial.ttf")) if p.is_file()), None)
    font_bold = next((p for p in (
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
        Path("/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf"),
        Path("C:/Windows/Fonts/arialbd.ttf")) if p.is_file()), None)
    if font_regular:
        pdf.add_font("Report", "", str(font_regular))
        if font_bold:
            pdf.add_font("Report", "B", str(font_bold))
        family = "Report"
    else:
        family = "Helvetica"
    def add_text(value, size=10, bold=False):
        pdf.set_font(family, "B" if bold and font_bold else "", size)
        safe = value if family == "Report" else value.encode("latin-1", "replace").decode("latin-1")
        # Fixed available width plus character wrapping handles long unbroken text
        # (for example generated metric summaries) without FPDF horizontal-space errors.
        pdf.multi_cell(w=190, h=5, text=safe, wrapmode="CHAR")
    pdf.add_page()
    add_text("CSALF: supervised late-fusion experiment", 17, True)
    add_text("RGB + IR segmentation | five trained seeds", 11)
    add_text(f"Generated UTC: {run_info['generated_utc']}")
    add_text(f"Dataset pairs: {run_info['pairs']} | train/val/test: {run_info['train_frames']}/{run_info['val_frames']}/{run_info['test_frames']}")
    add_text(f"Split: {run_info['split_source']}")
    add_text("Methods: L0 raw-logit average; L1 independently calibrated probability average; L2 plus a local IR support envelope; L3 full confidence-adaptive CSALF.", 10)
    add_text("Results (mean with 95% Student-t confidence interval across seeds)", 12, True)
    for row in aggregate:
        add_text(f"{row['method']}: image AP {row['image_ap_mean']:.4f}; pixel AP {row['pixel_ap_mean']:.4f} [{row['pixel_ap_ci95_low']:.4f}, {row['pixel_ap_ci95_high']:.4f}], "
                 f"AUROC {row['pixel_auroc_mean']:.4f}, F1@val threshold {row['pixel_f1_at_val_threshold_mean']:.4f}, AU-PRO@5% {row['au_pro_05_mean']:.4f}")
    add_text("Conclusion", 12, True)
    add_text(conclusion)
    add_text("Protocol: hyperparameters, calibration, fusion weights, and segmentation threshold were selected using validation only. The test split was used for final metric calculation. The 95% intervals use five seed-level results and should be interpreted cautiously with this small sample count.", 9)
    for title, image in (("Aggregate comparison", comparison_plot), ("Per-seed results", seed_plot), ("Qualitative test example", example_plot)):
        pdf.add_page()
        add_text(title, 14, True)
        pdf.image(str(image), x=10, y=28, w=190)
    pdf.output(str(out / "report.pdf"))


def write_markdown(out, rows, aggregate, details, split, meta_by_seed, example_id, conclusion, run_info):
    lines = ["# CSALF supervised late-fusion experiment", "", f"Generated (UTC): {run_info['generated_utc']}",
             f"Dataset: {run_info['pairs']} RGB/IR pairs, classes {run_info['classes']}; split: {split['source']}.",
             f"Frames: train {len(split['train'])}, validation {len(split['val'])}, test {len(split['test'])}; IR outliers excluded: {split['excluded_ir_outliers']}.",
             "", "## Method", "", "L0 uses a validation-selected static average of raw branch logits. L1 independently fits affine temperature calibration for RGB and IR before a static probability average. L2 adds a validation-selected 1–2 pixel local maximum envelope to IR probabilities. L3 adds normalized entropy confidence, local IR Sobel-gradient weighting, and weighted Noisy-OR. All learned parameters and thresholds use validation only; test labels are used only for final metrics.",
             "", "## Results", "", "Mean and 95% Student-t confidence interval across the five trained seeds.", "",
             "| Method | Image AUROC | Image AP | Pixel AUROC | Pixel AP | F1 at val threshold | Recall @ 1% FPR | Recall @ 5% FPR | AU-PRO @ 5% FPR |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in aggregate:
        lines.append(f"| {row['method']} | {row['image_auroc_mean']:.4f} | {row['image_ap_mean']:.4f} | "
                     f"{row['pixel_auroc_mean']:.4f} [{row['pixel_auroc_ci95_low']:.4f}, {row['pixel_auroc_ci95_high']:.4f}] | "
                     f"{row['pixel_ap_mean']:.4f} [{row['pixel_ap_ci95_low']:.4f}, {row['pixel_ap_ci95_high']:.4f}] | "
                     f"{row['pixel_f1_at_val_threshold_mean']:.4f} | {row['recall_at_fpr_01_mean']:.4f} | {row['recall_at_fpr_05_mean']:.4f} | {row['au_pro_05_mean']:.4f} |")
    lines += ["", "![Metric comparison](metrics_comparison.png)", "", "![Per-seed scores](per_seed_metrics.png)",
              "", "## Visual example", "", f"Test image `{example_id}`; see [qualitative image](qualitative_example.png).", "",
              "## Interpretation", "", conclusion,
              "", "## Validation-selected parameters", ""]
    for seed in SEEDS:
        d = details.get(seed, details.get(str(seed)))
        if not d:
            continue
        lines.append(f"- **Seed {seed}:** calibration RGB `T={d['rgb_calibration']['temperature']:.4g}, b={d['rgb_calibration']['bias']:.4g}`; "
                     f"IR `T={d['ir_calibration']['temperature']:.4g}, b={d['ir_calibration']['bias']:.4g}`; "
                     f"L0 RGB weight `{d['L0']['rgb_weight']}`, L1 RGB weight `{d['L1']['rgb_weight']}`, "
                     f"L2 radius `{d['L2']['radius_px']}`, alignment `{d['L2']['lambda_align']}`, L3 `{json.dumps(d['L3'], ensure_ascii=False)}`.")
    if not details:
        lines.append("Parameter details are unavailable in the saved summary-only recovery run; the metrics and maps are the original completed results.")
    lines += ["", "## Checkpoint files", ""]
    for seed in SEEDS:
        m = meta_by_seed.get(seed, meta_by_seed.get(str(seed)))
        if not m:
            continue
        lines.append(f"- Seed {seed}: `{m['checkpoint_name']}`, SHA-256 `{m['checkpoint_sha256']}`, {m['checkpoint_bytes']:,} bytes; encoder `{m['encoder']}`, IR norm `{m['ir_norm']}`.")
    if not meta_by_seed:
        lines.append("Checkpoint metadata was omitted while rebuilding reports from saved metrics and maps.")
    lines += ["", "## Limitations", "", "Metrics depend on the selected defect class IDs and dataset split. Five seeds provide limited precision for uncertainty estimates. Thermal intensities are model inputs and are not converted into physical temperature.", ""]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")


def write_report_zip(out):
    """Package report deliverables while excluding large intermediate logits cache."""
    import zipfile
    archive = out / "CSALF_report.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as bundle:
        for path in sorted(out.rglob("*")):
            if not path.is_file() or path == archive or "cache" in path.relative_to(out).parts:
                continue
            bundle.write(path, path.relative_to(out))
    return archive


def report_conclusion(aggregate):
    best = max(aggregate, key=lambda row: row["pixel_ap_mean"])
    baseline = next(row for row in aggregate if row["method"] == "L0")
    full = next(row for row in aggregate if row["method"] == "L3")
    delta = full["pixel_ap_mean"] - baseline["pixel_ap_mean"]
    return (f"{best['method']} had the highest mean pixel AP ({best['pixel_ap_mean']:.4f}). "
            f"L3 scored {full['pixel_ap_mean']:.4f} versus L0 at {baseline['pixel_ap_mean']:.4f} "
            f"(difference {delta:+.4f}). Interpret these results with the five-seed confidence intervals; "
            "they describe this dataset split and do not establish generalization to other sites.")


def finalize_reports(out, records, test_indices, test_ids, rows, aggregate, maps_by_method,
                    details, split, meta_by_seed, run_info, split_payload):
    comparison_plot = plot_metrics(aggregate, out)
    seed_plot = plot_seed_metrics(rows, out)
    example_plot, example_id = plot_examples(records, test_indices, maps_by_method, out)
    conclusion = report_conclusion(aggregate)
    write_markdown(out, rows, aggregate, details, split, meta_by_seed, example_id, conclusion, run_info)
    write_report_pdf(out, aggregate, comparison_plot, seed_plot, example_plot, conclusion, run_info)
    manifest = {"run": run_info, "checkpoints": meta_by_seed, "split": split_payload,
                "per_seed": details, "metrics_summary": aggregate}
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    archive = write_report_zip(out)
    print("\nCompleted. Report artifacts:", flush=True)
    for name in ("report.pdf", "report.md", "metrics_comparison.png", "per_seed_metrics.png",
                 "qualitative_example.png", "metrics_by_seed.csv", "metrics_summary.csv", "run_manifest.json"):
        print(f"  {out / name}", flush=True)
    print(f"  {archive}", flush=True)


def rebuild_reports_only(out, records, args):
    required = ("metrics_by_seed.csv", "metrics_summary.csv", "test_maps_mean.npz", "split.json")
    missing = [name for name in required if not (out / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Cannot rebuild reports; missing saved artifacts: {missing}")
    split_payload = json.loads((out / "split.json").read_text(encoding="utf-8"))
    record_index = {record["id"]: i for i, record in enumerate(records)}
    with np.load(out / "test_maps_mean.npz", allow_pickle=False) as saved:
        test_ids = [str(value) for value in saved["test_ids"]]
        maps_by_method = {name: saved[name].astype(np.float32) for name in ("L0", "L1", "L2", "L3")}
    if any(sample_id not in record_index for sample_id in test_ids):
        raise ValueError("Saved test map IDs do not match the current dataset; reports-only must use the same dataset")
    test_indices = [record_index[sample_id] for sample_id in test_ids]
    rows = read_csv_rows(out / "metrics_by_seed.csv")
    aggregate = read_csv_rows(out / "metrics_summary.csv")
    split = {"source": split_payload["source"], "train": split_payload["train"], "val": split_payload["val"],
             "test": split_payload["test"], "excluded_ir_outliers": split_payload.get("excluded_ir_outliers", 0)}
    run_info = {"generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "pairs": len(records),
                "train_frames": len(split["train"]), "val_frames": len(split["val"]), "test_frames": len(split["test"]),
                "split_source": split["source"], "classes": args.classes, "device": "saved results", "img_size": args.img_size}
    finalize_reports(out, records, test_indices, test_ids, rows, aggregate, maps_by_method,
                     {}, split, {}, run_info, split_payload)


def main():
    args = parse_args()
    if args.img_size < 64 or args.img_size % 32:
        raise ValueError("--img-size must be at least 64 and divisible by 32")
    torch.manual_seed(args.split_seed)
    np.random.seed(args.split_seed)
    random.seed(args.split_seed)
    out = Path(args.output_dir).resolve() if args.output_dir else Path(__file__).resolve().parent / "csalf_outputs"
    out.mkdir(parents=True, exist_ok=True)
    cache_dir = out / "cache"
    if args.reports_only:
        root = obtain_dataset(args)
        print(f"Rebuilding report from saved metrics/maps; dataset root: {root}", flush=True)
        records = load_records(root, args, "minmax_frame")
        rebuild_reports_only(out, records, args)
        return
    meta_by_seed = {}
    checkpoint_paths = {seed: find_checkpoint(args.weights_dir, seed) for seed in SEEDS}
    for seed, path in checkpoint_paths.items():
        meta = inspect_checkpoint(path)
        if meta["img_size"] != args.img_size:
            raise ValueError(f"Seed {seed} expects image size {meta['img_size']}, received {args.img_size}")
        meta_by_seed[seed] = meta
        print(f"Checkpoint seed {seed}: {path} ({meta['checkpoint_bytes']:,} bytes, SHA {meta['checkpoint_sha256'][:12]}…)", flush=True)
    preprocessing = {(m["ir_norm"], m["ir_bg_sigma"]) for m in meta_by_seed.values()}
    if len(preprocessing) != 1:
        raise ValueError(f"The five checkpoints disagree on IR preprocessing: {sorted(preprocessing)}")
    ir_norm, ir_bg_sigma = next(iter(preprocessing))
    root = obtain_dataset(args)
    print(f"Dataset root: {root}", flush=True)
    records = load_records(root, args, ir_norm)
    split = make_splits(root, records, args.split_seed)
    split_payload = {"source": split["source"], "train": [records[i]["id"] for i in split["train"]],
                     "val": [records[i]["id"] for i in split["val"]], "test": [records[i]["id"] for i in split["test"]],
                     "excluded_ir_outliers": split["excluded_ir_outliers"], "classes": args.classes}
    (out / "split.json").write_text(json.dumps(split_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    all_rows, details_by_seed, maps_by_method = [], {}, {m: [] for m in ("L0", "L1", "L2", "L3")}
    for seed in SEEDS:
        print(f"\nSeed {seed}: inference, validation tuning, final test metrics", flush=True)
        model, actual_meta = load_checkpoint(checkpoint_paths[seed])
        if actual_meta["checkpoint_sha256"] != meta_by_seed[seed]["checkpoint_sha256"]:
            raise RuntimeError(f"Checkpoint changed while preparing seed {seed}")
        rgb_logits, ir_logits = cache_logits(seed, model, meta_by_seed[seed], records, args, cache_dir, args.resume)
        del model
        gc.collect()
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()
        metrics, predictions, details = tune_seed(seed, rgb_logits, ir_logits, split["test"], records, split, out)
        all_rows.extend(metrics[m] for m in ("L0", "L1", "L2", "L3"))
        details_by_seed[seed] = details
        for method in maps_by_method:
            maps_by_method[method].append(predictions[method])
        del rgb_logits, ir_logits, predictions
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()
    aggregate = aggregate_metrics(all_rows)
    write_csv(out / "metrics_by_seed.csv", all_rows)
    write_csv(out / "metrics_summary.csv", aggregate)
    np.savez_compressed(out / "test_maps_mean.npz", **{m: np.mean(v, axis=0).astype(np.float16) for m, v in maps_by_method.items()},
                        test_ids=np.asarray([records[i]["id"] for i in split["test"]]))
    mean_maps = {m: np.mean(v, axis=0).astype(np.float32) for m, v in maps_by_method.items()}
    run_info = {"generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "pairs": len(records),
                "train_frames": len(split["train"]), "val_frames": len(split["val"]), "test_frames": len(split["test"]),
                "split_source": split["source"], "classes": args.classes, "ir_norm": ir_norm,
                "ir_bg_sigma": ir_bg_sigma, "device": str(DEVICE), "img_size": args.img_size}
    finalize_reports(out, records, split["test"], [records[i]["id"] for i in split["test"]],
                     all_rows, aggregate, mean_maps, details_by_seed, split, meta_by_seed,
                     run_info, split_payload)


if __name__ == "__main__":
    main()


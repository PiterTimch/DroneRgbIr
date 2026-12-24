"""Multi-class RGB+IR facade defect segmentation: supervised model with late fusion only.

Two U-Nets (one for RGB, one for IR) each predict background + K defect classes for every pixel.
Their logits are fused by a non-negative, validation-fitted multinomial calibrator.

Colab:
    !python facade_multiclass_supervised_late.py --mode CHECK     # which classes exist, how the split looks
    !python facade_multiclass_supervised_late.py --mode DEV       # quick trial
    !python facade_multiclass_supervised_late.py                  # full benchmark, 5 seeds
    !python facade_multiclass_supervised_late.py --predict NEW_FOLDER --weights model.pt
"""

import argparse
import copy
import csv
import gc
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
from dataclasses import asdict, dataclass, replace
from pathlib import Path


def ensure_dependencies():
    required = {"numpy": "numpy", "scipy": "scipy", "PIL": "pillow", "matplotlib": "matplotlib",
                "torch": "torch", "torchvision": "torchvision", "gdown": "gdown"}
    missing = [package for module, package in required.items() if importlib.util.find_spec(module) is None]
    if missing:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=True)


ensure_dependencies()

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from PIL import Image
from scipy import ndimage
from scipy.optimize import minimize
from scipy.special import logsumexp
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

MODALITIES = ("rgb", "ir")
FACADE_CLASS_NAMES = {1: "Cracks", 2: "Erosion", 3: "Hollow Areas", 4: "Peeling", 5: "Stains"}
CHANNELS = {"rgb": 3, "ir": 1}
EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PALETTE = np.array(
    [(0, 0, 0), (230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200), (245, 130, 48),
     (145, 30, 180), (70, 240, 240), (240, 50, 230), (210, 245, 60), (250, 190, 212)],
    dtype=np.uint8,
)
CLASS_METRICS = ("pixel_iou", "pixel_f1", "pixel_precision", "pixel_recall", "pixel_ap", "pixel_auroc",
                 "image_auroc", "image_ap", "image_precision", "image_recall", "image_f1", "image_accuracy")


@dataclass
class Config:
    run_mode: str = "FULL"
    source: str = "https://drive.google.com/file/d/1niASqIOoUOD_B4eg6HBie5x9i9OVkAqA/view?usp=sharing"
    work_dir: str = "/content"
    output_dir: str = ""
    data_dir: str = ""
    blacklist: str = ""
    classes: tuple = ()  # empty = every non-zero mask value found in the labels
    class_names: str = ""  # "1=crack,2=spalling"
    seeds: tuple = (42, 43, 44, 45, 46)
    split_seed: int = 42
    # Keep more native detail, then train on aligned crops to expose small defects.
    img_size: int = 384
    train_crop_size: int = 256
    batch_size: int = 16
    num_workers: int = min(4, os.cpu_count() or 1)
    epochs: int = 40
    patience: int = 10
    weight_decay: float = 1e-4
    encoder: str = "resnet34"
    pretrained: bool = True
    encoder_lr: float = 1e-4
    decoder_lr: float = 1e-3
    defect_share: float = 0.5
    focal_gamma: float = 2.0
    crop_focus_prob: float = 0.75
    class_sampling_power: float = 0.75
    dice_loss_weight: float = 1.0
    class_weight_power: float = 0.5
    max_class_weight: float = 10.0
    ir_norm: str = "minmax_frame"
    ir_bg_sigma: float = 15.0
    ir_outlier_z: float = 3.0
    ir_outlier_frac: float = 0.05
    dup_hamming: int = 6
    dup_similarity: float = 0.92
    max_cluster_frac: float = 0.15
    smooth_sigma: float = 1.0
    calibration_max_pixels_per_class: int = 10000
    calibration_l2: float = 1e-4
    calibration_max_iter: int = 250
    late_weights: tuple = (0.25, 0.5, 0.75)
    min_class_pixels: int = 16  # a class is "present" in a frame from this many pixels
    latency_images: int = 20


# ---------------------------------------------------------------- utilities


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def release_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def autocast():
    return torch.autocast(DEVICE.type, enabled=DEVICE.type == "cuda")


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(json_safe(payload), indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def nanmean(values):
    valid = [v for v in values if v is not None and math.isfinite(v)]
    return float(np.mean(valid)) if valid else float("nan")


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else float("nan")


# ---------------------------------------------------------------- data


def find_dataset_root(base, names=("RGB", "IR", "Label")):
    base = Path(base)
    if not base.is_dir():
        return None
    for candidate in [base] + sorted(p for p in base.rglob("*") if p.is_dir() and "__MACOSX" not in p.parts):
        if all((candidate / name).is_dir() for name in names):
            return candidate
    return None


def obtain_dataset(cfg):
    if cfg.data_dir:
        root = find_dataset_root(cfg.data_dir)
        if root is None:
            raise FileNotFoundError(f"RGB, IR and Label folders not found under {cfg.data_dir}")
        return root
    extract_dir = Path(cfg.work_dir) / "raw_dataset"
    marker = extract_dir / ".extracted"
    if not marker.exists():
        import gdown

        archive = Path(cfg.work_dir) / "Dataset.zip"
        archive.parent.mkdir(parents=True, exist_ok=True)
        match = re.search(r"/d/([\w-]+)|[?&]id=([\w-]+)", cfg.source)
        file_id = (match.group(1) or match.group(2)) if match else cfg.source.strip()
        if not archive.exists() or not zipfile.is_zipfile(archive):
            if gdown.download(id=file_id, output=str(archive), quiet=False) is None:
                raise RuntimeError("Google Drive download failed; check the sharing permissions of the file")
        if extract_dir.exists():
            shutil.rmtree(extract_dir)
        shutil.unpack_archive(str(archive), str(extract_dir))
        marker.touch()
    root = find_dataset_root(extract_dir)
    if root is None:
        raise FileNotFoundError(f"RGB, IR and Label folders not found under {extract_dir}")
    return root


def index_by_stem(folder):
    return {p.stem: p for p in sorted(folder.iterdir())
            if p.is_file() and p.suffix.lower() in EXTENSIONS and not p.name.startswith("._")}


def read_ir(path):
    with Image.open(path) as image:
        if image.mode.startswith("I;16"):
            return np.asarray(image, dtype=np.float32) / 65535.0
        if image.mode in ("I", "F"):
            array = np.asarray(image, dtype=np.float32)
            peak = float(array.max())
            return array / (65535.0 if peak > 255 else 255.0 if peak > 1 else 1.0)
        return np.asarray(image.convert("L"), dtype=np.float32) / 255.0


def normalize_ir(array, cfg):
    if cfg.ir_norm == "minmax_frame":
        low, high = float(array.min()), float(array.max())
        return (array - low) / (high - low) * 2.0 - 1.0 if high - low > 1e-8 else np.zeros_like(array)
    if cfg.ir_norm == "zscore_frame":
        return np.clip((array - array.mean()) / (array.std() + 1e-6), -5.0, 5.0)
    if cfg.ir_norm == "percentile_1_99":
        low, high = np.percentile(array, [1.0, 99.0])
        return (np.clip(array, low, high) - low) / max(1e-6, float(high - low)) * 2.0 - 1.0
    if cfg.ir_norm == "bg_subtract":
        residual = array - ndimage.gaussian_filter(array, sigma=cfg.ir_bg_sigma)
        return np.clip(residual / (residual.std() + 1e-6), -5.0, 5.0)
    raise ValueError(f"Unknown IR normalization: {cfg.ir_norm}")


def read_label(path, size):
    with Image.open(path) as image:
        if image.mode not in ("P", "L", "1", "I", "I;16"):
            raise ValueError(f"Label {path.name} has mode {image.mode}: only indexed (P) or single-channel "
                             "class masks are supported")
        values = np.asarray(image.resize(size, Image.Resampling.NEAREST))
    if int(values.min()) < 0 or int(values.max()) > 255:
        raise ValueError(f"Label {path.name} contains class values outside 0..255")
    return values.astype(np.uint8)


def load_pair(rgb_path, ir_path, cfg):
    size = (cfg.img_size, cfg.img_size)
    with Image.open(rgb_path) as image:
        rgb_image = image.convert("RGB")
    rgb = np.asarray(rgb_image.resize(size, Image.Resampling.BILINEAR), dtype=np.uint8)
    ir_raw = read_ir(ir_path)
    ir = np.asarray(Image.fromarray(ir_raw).resize(size, Image.Resampling.BILINEAR), dtype=np.float32)
    return rgb_image, rgb, ir_raw, normalize_ir(ir, cfg).astype(np.float32)


def load_records(root, cfg):
    maps = {name: index_by_stem(root / name) for name in ("RGB", "IR", "Label")}
    stems = sorted(set(maps["RGB"]) & set(maps["IR"]))
    if not stems:
        raise RuntimeError("No matching RGB and IR files were found")
    missing_labels = sorted(set(stems) - set(maps["Label"]))
    if missing_labels:
        print(f"WARNING: {len(missing_labels)} RGB/IR frames have no label file and are treated as background; "
              f"examples: {missing_labels[:10]}")
    blacklist = set()
    if cfg.blacklist:
        blacklist = {l.strip() for l in Path(cfg.blacklist).read_text(encoding="utf-8").splitlines() if l.strip()}
    records = []
    for stem in stems:
        rgb_image, rgb, ir_raw, ir = load_pair(maps["RGB"][stem], maps["IR"][stem], cfg)
        label_path = maps["Label"].get(stem)
        size = (cfg.img_size, cfg.img_size)
        label = np.zeros(size, dtype=np.uint8) if label_path is None else read_label(label_path, size)
        z_scores = np.abs(ir_raw - ir_raw.mean()) / (ir_raw.std() + 1e-8)
        gray = rgb_image.convert("L")
        hash_pixels = np.asarray(gray.resize((9, 8), Image.Resampling.BILINEAR), dtype=np.float32)
        thumb = np.asarray(gray.resize((32, 32), Image.Resampling.BILINEAR), dtype=np.float32).ravel()
        thumb = thumb - thumb.mean()
        records.append({
            "id": stem,
            "rgb": rgb,
            "ir": ir,
            "label": label,
            "excluded": bool((z_scores > cfg.ir_outlier_z).mean() > cfg.ir_outlier_frac) or stem in blacklist,
            "dhash": (hash_pixels[:, 1:] > hash_pixels[:, :-1]).ravel().astype(np.float32),
            "descriptor": thumb / (np.linalg.norm(thumb) + 1e-8),
        })
    return records


def resolve_classes(records, cfg):
    """Maps raw mask values to indices 1..K (0 = background and every unselected value)."""
    pixels, frames = {}, {}
    for record in records:
        counts = np.bincount(record["label"].ravel(), minlength=256)
        for value in np.nonzero(counts)[0]:
            pixels[int(value)] = pixels.get(int(value), 0) + int(counts[value])
            frames[int(value)] = frames.get(int(value), 0) + 1
    total = sum(pixels.values())
    print("Mask values found (value: share of pixels, frames):")
    for value in sorted(pixels):
        print(f"    {value}: {pixels[value] / total:.5f}, {frames[value]}")
    values = tuple(sorted(cfg.classes)) if cfg.classes else tuple(v for v in sorted(pixels) if v != 0)
    missing = [v for v in values if v not in pixels]
    if missing:
        raise ValueError(f"--classes {missing} do not occur in any mask")
    if len(values) < 2:
        raise RuntimeError(f"Multi-class training needs at least 2 defect classes, found {list(values)}")
    if len(values) > len(PALETTE) - 1:
        raise RuntimeError(f"{len(values)} mask values found: masks may be anti-aliased; set --classes explicitly")
    given = dict(item.split("=", 1) for item in cfg.class_names.split(",") if "=" in item)
    names = ["background"] + [given.get(str(v), FACADE_CLASS_NAMES.get(v, f"class_{v}")).strip() for v in values]
    lookup = np.zeros(256, dtype=np.uint8)
    for index, value in enumerate(values, 1):
        lookup[value] = index
    for record in records:
        record["mask"] = lookup[record["label"]]
        counts = np.bincount(record["mask"].ravel(), minlength=len(names))
        record["counts"] = counts
        record["present"] = counts[1:] >= cfg.min_class_pixels
    print("Classes: " + ", ".join(f"{i}={n}" for i, n in enumerate(names)))
    return values, names


# ---------------------------------------------------------------- leak-free split


def cluster_scenes(records, cfg):
    """Near-duplicate frames get one group id so they never end up in different splits."""
    bits = np.stack([r["dhash"] for r in records])
    descriptors = np.stack([r["descriptor"] for r in records]).astype(np.float32)
    count = len(records)
    candidates = []
    for start in range(0, count, 1024):
        chunk = slice(start, start + 1024)
        hamming = bits[chunk] @ (1.0 - bits).T + (1.0 - bits[chunk]) @ bits.T
        similarity = descriptors[chunk] @ descriptors.T
        rows, cols = np.nonzero((hamming <= cfg.dup_hamming) | (similarity >= cfg.dup_similarity))
        keep = rows + start < cols
        rows, cols = rows[keep], cols[keep]
        candidates.append(np.stack([rows + start, cols, hamming[rows, cols], similarity[rows, cols]], 1))
    candidates = np.concatenate(candidates)
    limit = max(2, int(math.ceil(cfg.max_cluster_frac * count)))
    max_hamming, min_similarity = cfg.dup_hamming, cfg.dup_similarity
    while True:
        parent = list(range(count))

        def find(node):
            while parent[node] != node:
                parent[node] = parent[parent[node]]
                node = parent[node]
            return node

        selected = candidates[(candidates[:, 2] <= max_hamming) | (candidates[:, 3] >= min_similarity)]
        for first, second in selected[:, :2].astype(int):
            a, b = find(first), find(second)
            if a != b:
                parent[max(a, b)] = min(a, b)
        labels = [find(i) for i in range(count)]
        if np.bincount(labels).max() <= limit or (max_hamming <= 2 and min_similarity >= 0.99):
            break
        max_hamming = max(2, max_hamming - 1)
        min_similarity = min(0.99, min_similarity + 0.01)
    for record, label in zip(records, labels):
        record["group"] = int(label)


def stratified_group_split(pool, shares, seed, attempts=300):
    """Splits whole scene groups so that every defect class is spread over the parts."""
    groups = {}
    for record in pool:
        groups.setdefault(record["group"], []).append(record)

    def vector(items):  # [frames, normal frames, frames with class 1, ..., frames with class K]
        present = np.stack([r["present"] for r in items])
        return np.r_[len(items), (~present.any(1)).sum(), present.sum(0)].astype(float)

    vectors = {g: vector(items) for g, items in groups.items()}
    totals = sum(vectors.values())
    safe = np.maximum(totals, 1.0)
    parts = list(shares)
    share = np.array([shares[p] for p in parts])
    rng = np.random.default_rng(seed)
    best = None
    for attempt in range(attempts):
        order = sorted(groups)
        rng.shuffle(order)
        if attempt % 2 == 0:  # place groups holding the rarest classes first
            order.sort(key=lambda g: min([safe[i] for i in range(2, len(safe)) if vectors[g][i]] or [1e18]))
        filled = np.zeros((len(parts), len(totals)))
        assignment = {}
        for group in order:
            after = filled + vectors[group]
            goal = share[:, None] * totals
            change = (((after - goal) / safe) ** 2 - ((filled - goal) / safe) ** 2).sum(1)
            chosen = int(np.argmin(change))
            assignment[group] = chosen
            filled[chosen] = after[chosen]
        if (filled[:, 0] == 0).any():
            continue
        missing = int(((filled[:, 2:] == 0) & (totals[2:] > 0)).sum())
        missing += 100 * int((filled[0, 2:] == 0).sum())  # a class missing from train is worst
        error = float(np.abs(filled / safe - share[:, None]).sum())
        if best is None or (missing, error) < best[0]:
            best = ((missing, error), assignment)
    if best is None:
        raise RuntimeError("Too few independent scene groups to build non-empty splits")
    return {p: [r for r in pool if best[1][r["group"]] == i] for i, p in enumerate(parts)}


def read_official_split(root, records):
    known = {r["id"] for r in records}
    official = {}
    for name in ("train", "test"):
        path = root / f"{name}.txt"
        if not path.is_file():
            return None
        tokens = re.split(r"[\s,;]+", path.read_text(encoding="utf-8-sig"))
        official[name] = {Path(t).stem for t in tokens if t} & known
        if not official[name]:
            return None
    return None if official["train"] & official["test"] else official


def build_splits(records, cfg, names, official):
    eligible = [r for r in records if not r["excluded"]]
    members, source = None, "visual scene clusters"
    if official:
        test = [r for r in eligible if r["id"] in official["test"]]
        test_groups = {r["group"] for r in test}
        pool = [r for r in eligible if r["id"] in official["train"] and r["group"] not in test_groups]
        if test and pool:
            candidate = {**stratified_group_split(pool, {"train": 0.8, "val": 0.2}, cfg.split_seed), "test": test}
            usable = all(np.any([r["present"] for r in part], axis=0).all() for part in (candidate["train"], test))
            if usable:
                members, source = candidate, "official train.txt/test.txt"
            else:
                print("WARNING: the official split misses some classes; using the scene-cluster split")
    if members is None:
        members = stratified_group_split(eligible, {"train": 0.6, "val": 0.15, "test": 0.25}, cfg.split_seed)
    scenes = {p: {r["group"] for r in members[p]} for p in members}
    for first, second in (("train", "val"), ("train", "test"), ("val", "test")):
        if scenes[first] & scenes[second]:
            raise RuntimeError(f"Leak between {first} and {second}")
    stats = {}
    for part, items in members.items():
        present = np.stack([r["present"] for r in items])
        pixel_totals = np.sum([r["counts"] for r in items], axis=0).astype(float)
        pixel_share = pixel_totals / max(float(pixel_totals.sum()), 1.0)
        stats[part] = {"frames": len(items), "normal_frames": int((~present.any(1)).sum()),
                       **{f"frames_with_{n}": int(c) for n, c in zip(names[1:], present.sum(0))},
                       **{f"pixel_share_{n}": round(float(pixel_share[i]), 6)
                          for i, n in enumerate(names)}}
    print(f"Split source: {source}")
    for part, values in stats.items():
        print(f"    {part}: {values}")
    warnings = [f"class {n} is absent from {part}" for part in members
                for n in names[1:] if not stats[part][f"frames_with_{n}"]]
    # Report distribution shifts explicitly; keep the official test set untouched.
    for name in names[1:]:
        train_rate = stats["train"][f"frames_with_{name}"] / max(stats["train"]["frames"], 1)
        test_rate = stats["test"][f"frames_with_{name}"] / max(stats["test"]["frames"], 1)
        if abs(train_rate - test_rate) >= 0.20:
            warnings.append(f"{name} frame prevalence differs train/test by {train_rate:.1%}/{test_rate:.1%}; review split representativeness")
    for text in warnings:
        print(f"WARNING: {text}")
    ids = {p: [r["id"] for r in members[p]] for p in members}
    digest = hashlib.sha256(json.dumps([source, ids], sort_keys=True).encode()).hexdigest()
    return {"source": source, "ids": ids, "stats": stats, "warnings": warnings, "sha256": digest}


class PairDataset(Dataset):
    def __init__(self, records):
        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        rgb = (record["rgb"].astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        return {"rgb": torch.from_numpy(rgb.transpose(2, 0, 1).copy()),
                "ir": torch.from_numpy(record["ir"].copy()).unsqueeze(0),
                "mask": torch.from_numpy(record["mask"].copy())}


def make_loader(records, cfg, train=False, seed=0, batch_size=None, workers=None):
    batch_size = batch_size or cfg.batch_size
    workers = cfg.num_workers if workers is None else workers
    generator = torch.Generator().manual_seed(seed)
    sampler = None
    if train:  # frames with rare classes are drawn more often
        present = np.stack([r["present"] for r in records])
        frequency = np.maximum(present.sum(0), 1)
        defective = present.any(1)
        # Each rare-class frame gets more sampling mass; multi-class frames remain useful.
        class_mass = frequency.astype(np.float64) ** (-cfg.class_sampling_power)
        weights = (present * class_mass).sum(1)
        if defective.any() and (~defective).any():
            weights[defective] *= cfg.defect_share / weights[defective].sum()
            weights[~defective] = (1.0 - cfg.defect_share) / (~defective).sum()
        else:
            weights = np.where(defective, weights, 1.0)
        sampler = WeightedRandomSampler(torch.as_tensor(weights, dtype=torch.double), len(records),
                                        replacement=True, generator=generator)
    return DataLoader(PairDataset(records), batch_size=batch_size, sampler=sampler,
                      drop_last=train and len(records) > batch_size, num_workers=workers,
                      pin_memory=DEVICE.type == "cuda", generator=generator)


def augment(batch, cfg):
    count = batch["rgb"].size(0)
    horizontal, vertical, swap = (torch.rand(count, device=DEVICE) < 0.5 for _ in range(3))
    result = {}
    for key, value in batch.items():
        shape = (-1,) + (1,) * (value.dim() - 1)
        value = torch.where(horizontal.view(shape), value.flip(-1), value)
        value = torch.where(vertical.view(shape), value.flip(-2), value)
        result[key] = torch.where(swap.view(shape), value.transpose(-1, -2), value)
    scale = 0.8 + 0.4 * torch.rand(count, 1, 1, 1, device=DEVICE)
    shift = 0.6 * (torch.rand(count, 1, 1, 1, device=DEVICE) - 0.5)
    result["rgb"] = result["rgb"] * scale + shift
    # Crop all modalities and labels at identical coordinates. Most crops are
    # centered on a labeled defect pixel; the remainder preserve context/background.
    crop = cfg.train_crop_size
    if crop and crop < result["mask"].shape[-1]:
        cropped = {key: [] for key in result}
        h, w = result["mask"].shape[-2:]
        for i in range(count):
            ys, xs = torch.where(result["mask"][i] > 0)
            focus = len(ys) and torch.rand((), device=DEVICE).item() < cfg.crop_focus_prob
            if focus:
                point = int(torch.randint(len(ys), (), device=DEVICE).item())
                cy, cx = int(ys[point]), int(xs[point])
                top = min(max(cy - crop // 2, 0), h - crop)
                left = min(max(cx - crop // 2, 0), w - crop)
            else:
                top = int(torch.randint(h - crop + 1, (), device=DEVICE).item())
                left = int(torch.randint(w - crop + 1, (), device=DEVICE).item())
            for key, value in result.items():
                cropped[key].append(value[i, ..., top:top + crop, left:left + crop])
        return {key: torch.stack(items) for key, items in cropped.items()}
    return result


def to_device(batch):
    return {k: v.to(DEVICE, non_blocking=True) for k, v in batch.items()}


# ---------------------------------------------------------------- model


SEG_WIDTHS = (16, 64, 64, 128, 256, 512)


class DecoderBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels + skip_channels, out_channels, 3, 1, 1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
        )

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.block(torch.cat([x, skip], dim=1))


class SegmentationNet(nn.Module):
    """U-Net with an ImageNet ResNet encoder; one output channel per class including background."""

    def __init__(self, name, channels, classes, pretrained):
        super().__init__()
        network = torchvision.models.get_model(name, weights="IMAGENET1K_V1" if pretrained else None)
        self.expand = channels == 1
        self.full = nn.Sequential(nn.Conv2d(channels, SEG_WIDTHS[0], 3, 1, 1, bias=False),
                                  nn.BatchNorm2d(SEG_WIDTHS[0]), nn.ReLU(inplace=True))
        self.stem = nn.Sequential(network.conv1, network.bn1, network.relu)
        self.pool = network.maxpool
        self.layers = nn.ModuleList([network.layer1, network.layer2, network.layer3, network.layer4])
        ins, skips, outs = (512, 256, 128, 64, 32), (256, 128, 64, 64, 16), (256, 128, 64, 32, 16)
        self.decoders = nn.ModuleList([DecoderBlock(a, b, c) for a, b, c in zip(ins, skips, outs)])
        self.head = nn.Conv2d(outs[-1], classes, 1)

    def forward(self, x):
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


def segmentation_loss(logits, target, class_weights, gamma, dice_weight=1.0):
    """Class-weighted focal cross-entropy plus Dice averaged over the classes present in the batch."""
    logits = logits.float()
    log_probabilities = F.log_softmax(logits, dim=1)
    log_true = log_probabilities.gather(1, target.unsqueeze(1)).squeeze(1)
    weights = class_weights[target]
    focal = (weights * (1.0 - log_true.exp()) ** gamma * -log_true).sum() / weights.sum()
    probabilities = log_probabilities.exp()
    one_hot = F.one_hot(target, logits.size(1)).permute(0, 3, 1, 2).float()
    intersection = (probabilities * one_hot).sum((0, 2, 3))
    cardinality = probabilities.sum((0, 2, 3)) + one_hot.sum((0, 2, 3))
    dice = 1.0 - (2.0 * intersection + 1.0) / (cardinality + 1.0)
    present = one_hot.sum((0, 2, 3))[1:] > 0
    return focal + dice_weight * (dice[1:][present].mean() if present.any() else 0.0)


def smooth(probabilities, sigma):
    if sigma <= 0:
        return probabilities
    radius = int(3 * sigma + 0.5)
    coords = torch.arange(-radius, radius + 1, device=probabilities.device, dtype=torch.float32)
    kernel = torch.exp(-(coords**2) / (2 * sigma**2))
    kernel = kernel / kernel.sum()
    channels = probabilities.size(1)
    x = F.pad(probabilities, [radius] * 4, mode="reflect")
    x = F.conv2d(x, kernel.view(1, 1, 1, -1).repeat(channels, 1, 1, 1), groups=channels)
    return F.conv2d(x, kernel.view(1, 1, -1, 1).repeat(channels, 1, 1, 1), groups=channels)


def branch_logits(network, inputs):
    with autocast():
        logits = network(inputs)
    return logits.float()


def branch_probabilities(network, inputs, cfg):
    return smooth(branch_logits(network, inputs).softmax(1), cfg.smooth_sigma)


@torch.no_grad()
def predict_branch(network, modality, loader, cfg):
    network.eval()
    outputs = [branch_probabilities(network, to_device(b)[modality], cfg).cpu().numpy().astype(np.float16)
               for b in loader]
    result = np.concatenate(outputs)
    if not np.isfinite(result).all():
        raise FloatingPointError("Probabilities contain NaN or infinite values")
    return result


@torch.no_grad()
def predict_branch_logits(network, modality, loader):
    network.eval()
    outputs = [branch_logits(network, to_device(batch)[modality]).cpu().numpy().astype(np.float16)
               for batch in loader]
    result = np.concatenate(outputs)
    if not np.isfinite(result).all():
        raise FloatingPointError("Logits contain NaN or infinite values")
    return result


def fit_convex_calibrator(rgb_logits, ir_logits, masks, cfg, seed):
    """Fit a convex multinomial late-fusion calibrator on validation pixels only.

    For each class c: score_c = bias_c + beta_rgb*z_rgb,c + beta_ir*z_ir,c,
    with shared non-negative branch coefficients. Background bias is fixed at zero to
    identify the softmax. Stratified pixels carry inverse sampling weights so
    the objective estimates ordinary validation cross-entropy, not a balanced prior.
    """
    classes = rgb_logits.shape[1]
    if ir_logits.shape != rgb_logits.shape or masks.shape != (rgb_logits.shape[0], *rgb_logits.shape[2:]):
        raise ValueError("RGB logits, IR logits and validation masks have incompatible shapes")
    flat_truth = masks.reshape(-1).astype(np.int64)
    per_frame = masks.shape[1] * masks.shape[2]
    totals = np.bincount(flat_truth, minlength=classes)
    rng = np.random.default_rng(seed)
    selected, sample_weights = [], []
    for class_id in range(classes):
        positions = np.flatnonzero(flat_truth == class_id)
        if not positions.size:
            raise ValueError(f"Validation split has no pixels for class {class_id}; cannot calibrate fusion")
        take = min(len(positions), cfg.calibration_max_pixels_per_class)
        chosen = rng.choice(positions, size=take, replace=False) if take < len(positions) else positions
        selected.append(chosen)
        sample_weights.append(np.full(take, totals[class_id] / take, dtype=np.float64))
    pixel_ids = np.concatenate(selected)
    importance = np.concatenate(sample_weights)
    labels = flat_truth[pixel_ids]
    frame = pixel_ids // per_frame
    offset = pixel_ids % per_frame
    row, col = offset // masks.shape[2], offset % masks.shape[2]
    rgb_sample = rgb_logits.transpose(0, 2, 3, 1)[frame, row, col].astype(np.float64)
    ir_sample = ir_logits.transpose(0, 2, 3, 1)[frame, row, col].astype(np.float64)
    norm = importance.sum()
    # Parameter layout: non-background class biases and two shared branch slopes.
    bias_count = classes - 1
    initial = np.r_[np.zeros(bias_count), 1.0, 1.0].astype(np.float64)
    bounds = [(None, None)] * bias_count + [(0.0, None)] * 2

    def objective(parameters):
        bias = np.r_[0.0, parameters[:bias_count]]
        rgb_beta, ir_beta = parameters[bias_count:]
        scores = bias + rgb_sample * rgb_beta + ir_sample * ir_beta
        log_partition = logsumexp(scores, axis=1)
        loss = np.sum(importance * (log_partition - scores[np.arange(len(labels)), labels])) / norm
        loss += .5 * cfg.calibration_l2 * (rgb_beta ** 2 + ir_beta ** 2)
        residual = np.exp(scores - log_partition[:, None])
        residual[np.arange(len(labels)), labels] -= 1.0
        residual *= (importance / norm)[:, None]
        grad_bias = residual[:, 1:].sum(0)
        grad_rgb = np.sum(residual * rgb_sample) + cfg.calibration_l2 * rgb_beta
        grad_ir = np.sum(residual * ir_sample) + cfg.calibration_l2 * ir_beta
        return float(loss), np.r_[grad_bias, grad_rgb, grad_ir]

    fitted = minimize(objective, initial, method="L-BFGS-B", jac=True, bounds=bounds,
                      options={"maxiter": cfg.calibration_max_iter, "ftol": 1e-10, "maxls": 30})
    if not np.isfinite(fitted.fun) or not np.isfinite(fitted.x).all():
        raise FloatingPointError("Validation-fitted fusion calibration is not finite")
    if not fitted.success:
        print(f"WARNING: convex fusion calibration reached its stopping condition: {fitted.message}", flush=True)
    bias = np.r_[0.0, fitted.x[:bias_count]]
    rgb_beta, ir_beta = fitted.x[bias_count:]
    total_slope = float(rgb_beta + ir_beta)
    rgb_weight = float(rgb_beta / max(total_slope, 1e-12))
    return {"type": "convex_multinomial_logit", "bias": bias.tolist(),
            "rgb_slopes": [float(rgb_beta)], "ir_slopes": [float(ir_beta)],
            "effective_rgb_weight": rgb_weight, "effective_rgb_weight_mean": rgb_weight,
            "effective_temperature": float(1.0 / total_slope) if total_slope > 1e-12 else None,
            "l2": float(cfg.calibration_l2), "validation_pixels_used": int(len(labels)),
            "validation_weighted_nll": float(fitted.fun), "optimizer_success": bool(fitted.success),
            "optimizer_message": str(fitted.message)}


def calibrated_fusion_logits(rgb_logits, ir_logits, calibration):
    device = rgb_logits.device
    bias = torch.as_tensor(calibration["bias"], dtype=torch.float32, device=device).view(1, -1, 1, 1)
    rgb_beta = torch.as_tensor(calibration["rgb_slopes"], dtype=torch.float32, device=device).view(1, 1, 1, 1)
    ir_beta = torch.as_tensor(calibration["ir_slopes"], dtype=torch.float32, device=device).view(1, 1, 1, 1)
    return bias + rgb_beta * rgb_logits.float() + ir_beta * ir_logits.float()


def calibrated_probabilities(rgb_logits, ir_logits, calibration, cfg, chunk_size=4):
    outputs = []
    for start in range(0, len(rgb_logits), chunk_size):
        rgb_batch = torch.from_numpy(rgb_logits[start:start + chunk_size].astype(np.float32))
        ir_batch = torch.from_numpy(ir_logits[start:start + chunk_size].astype(np.float32))
        probabilities = calibrated_fusion_logits(rgb_batch, ir_batch, calibration).softmax(1)
        outputs.append(smooth(probabilities, cfg.smooth_sigma).numpy().astype(np.float16))
    return np.concatenate(outputs)


def fuse(first, second, method, weight):
    """first = RGB and second = IR probabilities, shape (..., classes, H, W)."""
    if method == "max":
        result = np.maximum(first, second)
        return result / result.sum(axis=-3, keepdims=True)
    return weight * first + (1.0 - weight) * second


# ---------------------------------------------------------------- metrics


def midpoint_threshold(ordered, index):
    """Halfway to the next lower score, so that the threshold does not sit exactly on a validation sample."""
    lower = ordered[index + 1] if index + 1 < ordered.size else ordered[index]
    return float((ordered[index] + lower) / 2.0)


def ranking_metrics(labels, scores):
    """AUROC, average precision and the F1-optimal threshold for one binary problem."""
    labels = np.asarray(labels).ravel() > 0
    scores = np.asarray(scores, dtype=np.float32).ravel()
    positives = int(labels.sum())
    negatives = labels.size - positives
    if positives == 0 or negatives == 0:
        threshold = float("nan")
        return {"auroc": float("nan"), "ap": float("nan"), "threshold": threshold}
    order = np.argsort(-scores, kind="stable")
    ordered = scores[order]
    cumulative = np.cumsum(labels[order], dtype=np.int64)
    ends = np.r_[np.nonzero(ordered[1:] != ordered[:-1])[0], labels.size - 1]
    true_positive = cumulative[ends].astype(np.float64)
    false_positive = ends + 1 - true_positive
    tpr = np.r_[0.0, true_positive / positives]
    fpr = np.r_[0.0, false_positive / negatives]
    f1 = 2.0 * true_positive / (ends + 1 + positives)
    return {"auroc": float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2.0)),
            "ap": float(np.sum(np.diff(tpr) * true_positive / (true_positive + false_positive))),
            "threshold": midpoint_threshold(ordered, ends[int(np.argmax(f1))])}


def mean_pixel_ap(probabilities, masks):
    return nanmean([ranking_metrics(masks == c, probabilities[:, c])["ap"] for c in range(1, probabilities.shape[1])])


def selection_score(probabilities, masks):
    """Select by defect-only macro IoU, then pixel mAP.

    Ranking metrics alone are not enough: a model can rank pixels well and still label the background as a defect.
    """
    classes = probabilities.shape[1]
    confusion = confusion_matrix(masks, probabilities.argmax(1), classes)
    diagonal, union = np.diag(confusion), confusion.sum(0) + confusion.sum(1) - np.diag(confusion)
    miou = nanmean([ratio(diagonal[c], union[c]) if confusion[c].sum() else float("nan")
                    for c in range(1, classes)])
    precision = mean_pixel_ap(probabilities, masks)
    return (miou if math.isfinite(miou) else 0.0, precision if math.isfinite(precision) else 0.0)


def confusion_matrix(truth, predicted, classes):
    index = truth.astype(np.int64).ravel() * classes + predicted.astype(np.int64).ravel()
    return np.bincount(index, minlength=classes * classes).reshape(classes, classes)


def dominant_class(counts, min_pixels):
    """One label per frame: the defect class with the largest area, or 0 (no defect)."""
    areas = np.where(counts[1:] >= min_pixels, counts[1:], 0)
    return int(np.argmax(areas)) + 1 if areas.max() > 0 else 0


def image_presence(masks, classes, min_pixels):
    return np.stack([np.bincount(m.ravel(), minlength=classes)[1:] >= min_pixels for m in masks])


def image_thresholds(probabilities, masks, cfg):
    """Per-class (and 'any defect') image thresholds that maximize F1 on validation."""
    classes = probabilities.shape[1]
    presence = image_presence(masks, classes, cfg.min_class_pixels)
    scores = probabilities[:, 1:].max((2, 3)).astype(np.float32)
    per_class = [ranking_metrics(presence[:, i], scores[:, i])["threshold"] for i in range(classes - 1)]
    any_score = (1.0 - probabilities[:, 0].astype(np.float32)).max((1, 2))
    any_threshold = ranking_metrics(presence.any(1), any_score)["threshold"]
    return [t if math.isfinite(t) else 0.5 for t in per_class], any_threshold if math.isfinite(any_threshold) else 0.5


def evaluate(probabilities, masks, thresholds, names, cfg):
    classes = len(names)
    predicted = probabilities.argmax(1).astype(np.uint8)
    confusion = confusion_matrix(masks, predicted, classes)
    truth_total, predicted_total, diagonal = confusion.sum(1), confusion.sum(0), np.diag(confusion)
    iou = [ratio(diagonal[c], truth_total[c] + predicted_total[c] - diagonal[c]) if truth_total[c] else float("nan")
           for c in range(classes)]
    presence = image_presence(masks, classes, cfg.min_class_pixels)
    scores = probabilities[:, 1:].max((2, 3)).astype(np.float32)
    class_thresholds, any_threshold = thresholds
    detected = scores >= np.asarray(class_thresholds, dtype=np.float32)

    per_class = {}
    for c in range(1, classes):
        pixel = ranking_metrics(masks == c, probabilities[:, c])
        image = ranking_metrics(presence[:, c - 1], scores[:, c - 1])
        truth, found = presence[:, c - 1], detected[:, c - 1]
        tp, fp, fn = int((truth & found).sum()), int((~truth & found).sum()), int((truth & ~found).sum())
        in_test = bool(truth_total[c])
        per_class[names[c]] = {
            "pixel_iou": iou[c],
            "pixel_f1": ratio(2 * diagonal[c], truth_total[c] + predicted_total[c]) if in_test else float("nan"),
            "pixel_precision": ratio(diagonal[c], predicted_total[c]) if predicted_total[c] else (0.0 if in_test else float("nan")),
            "pixel_recall": ratio(diagonal[c], truth_total[c]),
            "pixel_ap": pixel["ap"],
            "pixel_auroc": pixel["auroc"],
            "image_auroc": image["auroc"],
            "image_ap": image["ap"],
            "image_precision": (tp / (tp + fp) if tp + fp else 0.0) if truth.any() else float("nan"),
            "image_recall": ratio(tp, tp + fn),
            "image_f1": ratio(2 * tp, 2 * tp + fp + fn) if truth.any() else float("nan"),
            "image_accuracy": float((truth == found).mean()),
        }

    # one label per frame
    true_dominant = [dominant_class(np.bincount(m.ravel(), minlength=classes), cfg.min_class_pixels) for m in masks]
    found_dominant = [dominant_class(np.bincount(m.ravel(), minlength=classes), cfg.min_class_pixels) for m in predicted]
    image_confusion = confusion_matrix(np.array(true_dominant), np.array(found_dominant), classes)
    present = image_confusion.sum(1) > 0
    image_recall = np.diag(image_confusion)[present] / image_confusion.sum(1)[present]
    image_f1 = 2 * np.diag(image_confusion)[present] / (image_confusion.sum(1) + image_confusion.sum(0))[present]

    # defect vs no defect, comparable with the earlier binary benchmark
    any_map = 1.0 - probabilities[:, 0].astype(np.float32)
    any_score = any_map.max((1, 2))
    binary_pixel = ranking_metrics(masks > 0, any_map)
    binary_image = ranking_metrics(presence.any(1), any_score)

    # type accuracy: on true defect pixels, is the most probable *defect* class the right one?
    defect = masks > 0
    type_predicted = probabilities[:, 1:].argmax(1) + 1
    hit_found = int(((predicted > 0) & defect).sum())

    mean = lambda key: nanmean([v[key] for v in per_class.values()])
    overall = {
        "pixel_accuracy": ratio(diagonal.sum(), confusion.sum()),
        "pixel_accuracy_all_background": ratio(truth_total[0], confusion.sum()),
        "pixel_mean_class_accuracy": nanmean([ratio(diagonal[c], truth_total[c]) for c in range(classes)]),
        "pixel_miou_with_background": nanmean(iou),
        "pixel_miou_defects": mean("pixel_iou"),
        "pixel_fw_iou": float(sum(truth_total[c] * iou[c] for c in range(classes) if truth_total[c]) / confusion.sum()),
        "pixel_macro_f1": mean("pixel_f1"),
        "pixel_macro_precision": mean("pixel_precision"),
        "pixel_macro_recall": mean("pixel_recall"),
        "pixel_map": mean("pixel_ap"),
        "pixel_macro_auroc": mean("pixel_auroc"),
        "defect_type_pixel_accuracy": float((type_predicted[defect] == masks[defect]).mean()) if defect.any() else float("nan"),
        "image_dominant_accuracy": float(np.mean(np.array(true_dominant) == np.array(found_dominant))),
        "image_dominant_balanced_accuracy": float(image_recall.mean()),
        "image_dominant_macro_f1": float(image_f1.mean()),
        "image_exact_match_accuracy": float((presence == detected).all(1).mean()),
        "image_macro_auroc": mean("image_auroc"),
        "image_map": mean("image_ap"),
        "image_macro_precision": mean("image_precision"),
        "image_macro_recall": mean("image_recall"),
        "image_macro_f1": mean("image_f1"),
        "binary_pixel_auroc": binary_pixel["auroc"],
        "binary_pixel_ap": binary_pixel["ap"],
        "binary_pixel_iou": ratio(hit_found, int(((predicted > 0) | defect).sum())),
        "binary_image_auroc": binary_image["auroc"],
        "binary_image_ap": binary_image["ap"],
        "binary_image_accuracy": float(((any_score >= any_threshold) == presence.any(1)).mean()),
    }
    return {"overall": overall, "per_class": per_class,
            "pixel_confusion": confusion.tolist(), "image_confusion": image_confusion.tolist()}


# ---------------------------------------------------------------- training


def train_branch(network, modality, train_records, val_loader, val_masks, class_weights, cfg, seed):
    loader = make_loader(train_records, cfg, train=True, seed=seed)
    owned = {id(p) for module in (network.stem, network.layers) for p in module.parameters()}
    optimizer = torch.optim.AdamW(
        [{"params": [p for p in network.parameters() if id(p) in owned], "lr": cfg.encoder_lr},
         {"params": [p for p in network.parameters() if id(p) not in owned], "lr": cfg.decoder_lr}],
        weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    scaler = torch.amp.GradScaler(DEVICE.type, enabled=DEVICE.type == "cuda")
    best_score, best_state, stale, history = (-1.0, -1.0), None, 0, []
    for epoch in range(1, cfg.epochs + 1):
        network.train()
        losses = []
        for batch in loader:
            batch = augment(to_device(batch), cfg)
            optimizer.zero_grad(set_to_none=True)
            with autocast():
                logits = network(batch[modality])
            loss = segmentation_loss(logits, batch["mask"].long(), class_weights, cfg.focal_gamma,
                                     cfg.dice_loss_weight)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses.append(loss.item())
        scheduler.step()
        score = selection_score(predict_branch(network, modality, val_loader, cfg), val_masks)
        train_loss = float(np.mean(losses))
        history.append({"epoch": epoch, "train_loss": train_loss, "val_pixel_miou": score[0], "val_pixel_map": score[1]})
        print(f"    [{modality}] epoch {epoch}/{cfg.epochs} train={train_loss:.4f} val_mIoU={score[0]:.4f} val_mAP={score[1]:.4f}", flush=True)
        if not math.isfinite(train_loss):
            raise FloatingPointError("Training loss is not finite")
        if score > best_score:
            best_score, best_state, stale = score, copy.deepcopy(network.state_dict()), 0
        else:
            stale += 1
            if stale >= cfg.patience:
                break
    network.load_state_dict(best_state)
    network.eval()
    return history


@torch.no_grad()
def measure_latency(networks, calibration, records, cfg):
    loader = make_loader(records[: cfg.latency_images], cfg, batch_size=1, workers=0)
    batches = [to_device(b) for b in loader]

    def run(batch):
        logits = [branch_logits(networks[m], batch[m]) for m in MODALITIES]
        probabilities = calibrated_fusion_logits(logits[0], logits[1], calibration).softmax(1)
        return smooth(probabilities, cfg.smooth_sigma).argmax(1)

    for batch in batches[:3]:
        run(batch)
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    for batch in batches:
        run(batch).sum().item()
    return 1000.0 * (time.perf_counter() - start) / len(batches)


def execute_run(cfg, seed, lookup, split, values, names, out, stem):
    set_seed(seed)
    release_memory()
    if DEVICE.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    parts = {p: [lookup[i] for i in ids] for p, ids in split["ids"].items()}
    val_loader = make_loader(parts["val"], cfg)
    test_loader = make_loader(parts["test"], cfg)
    val_masks = np.stack([r["mask"] for r in parts["val"]])
    test_masks = np.stack([r["mask"] for r in parts["test"]])
    pixels = np.sum([r["counts"] for r in parts["train"]], axis=0).astype(float)
    weights = np.clip((pixels[0] / np.maximum(pixels, 1.0)) ** cfg.class_weight_power,
                      1.0, cfg.max_class_weight)
    class_weights = torch.tensor(weights, dtype=torch.float32, device=DEVICE)

    networks, history = {}, {}
    start = time.perf_counter()
    for modality in MODALITIES:
        set_seed(seed)
        networks[modality] = SegmentationNet(cfg.encoder, CHANNELS[modality], len(names), cfg.pretrained).to(DEVICE)
        history[modality] = train_branch(networks[modality], modality, parts["train"], val_loader, val_masks,
                                         class_weights, cfg, seed)
    train_sec = time.perf_counter() - start

    # Fit only the small convex fusion calibrator on validation logits; U-Net weights stay fixed.
    val_logits = [predict_branch_logits(networks[m], m, val_loader) for m in MODALITIES]
    calibration = fit_convex_calibrator(val_logits[0], val_logits[1], val_masks, cfg, seed)
    val_probabilities = calibrated_probabilities(val_logits[0], val_logits[1], calibration, cfg)
    score = selection_score(val_probabilities, val_masks)
    thresholds = image_thresholds(val_probabilities, val_masks, cfg)
    temperature = calibration["effective_temperature"]
    temperature_text = f"{temperature:.4g}" if temperature is not None else "n/a"
    print("    late fusion: convex calibrated "
          f"(effective RGB weight {calibration['effective_rgb_weight']:.3f}, T_eff={temperature_text}; "
          f"val mIoU={score[0]:.4f}, val mAP={score[1]:.4f})", flush=True)
    del val_logits, val_probabilities

    test_logits = [predict_branch_logits(networks[m], m, test_loader) for m in MODALITIES]
    probabilities = calibrated_probabilities(test_logits[0], test_logits[1], calibration, cfg)
    del test_logits
    result = evaluate(probabilities, test_masks, thresholds, names, cfg)
    result.update({
        "seed": seed,
        "late_fusion": {"method": "convex_calibrated",
                        "rgb_weight": calibration["effective_rgb_weight_mean"]},
        "fusion_calibration": calibration,
        "image_thresholds": {"per_class": thresholds[0], "any_defect": thresholds[1]},
        "costs": {
            "num_params": sum(p.numel() for n in networks.values() for p in n.parameters()),
            "train_sec": train_sec,
            "latency_ms": measure_latency(networks, calibration, parts["test"], cfg),
            "peak_gpu_mb": torch.cuda.max_memory_allocated() / 1024**2 if DEVICE.type == "cuda" else float("nan"),
        },
        "history": history,
    })
    (out / "weights").mkdir(parents=True, exist_ok=True)
    torch.save({
        "config": {k: v for k, v in asdict(cfg).items()},
        "class_values": list(values),
        "class_names": list(names),
        "method": "convex_calibrated",
        "weight": float(calibration["effective_rgb_weight_mean"]),
        "calibration": calibration,
        "class_thresholds": [float(t) for t in thresholds[0]],
        "state_dicts": {m: {k: v.cpu() for k, v in n.state_dict().items()} for m, n in networks.items()},
    }, out / "weights" / f"{stem}.pt")
    predictions = probabilities.argmax(1).astype(np.uint8)
    (out / "raw").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "raw" / f"{stem}.npz", ids=np.array(split["ids"]["test"]), predicted=predictions,
                        truth=test_masks, image_scores=probabilities[:, 1:].max((2, 3)))
    render_examples(out / "figures" / f"examples_seed{seed}.png", parts["test"], predictions, names)
    render_confusion(out / "figures" / f"confusion_pixel_seed{seed}.png", result["pixel_confusion"], names, "pixels")
    render_confusion(out / "figures" / f"confusion_image_seed{seed}.png", result["image_confusion"], names,
                     "frames (dominant class)")
    write_json(out / "results" / f"{stem}.json", result)
    release_memory()
    return result


# ---------------------------------------------------------------- outputs


def render_confusion(path, confusion, names, unit):
    path.parent.mkdir(parents=True, exist_ok=True)
    matrix = np.array(confusion, dtype=float)
    share = matrix / np.maximum(matrix.sum(1, keepdims=True), 1)
    size = max(5, 0.9 * len(names) + 2)
    figure, axis = plt.subplots(figsize=(size, size))
    axis.imshow(share, cmap="Blues", vmin=0, vmax=1)
    axis.set_xticks(range(len(names)), names, rotation=45, ha="right")
    axis.set_yticks(range(len(names)), names)
    axis.set_xlabel("predicted")
    axis.set_ylabel("true")
    axis.set_title(f"Confusion matrix, {unit}: row share (count)", fontsize=10)
    for i in range(len(names)):
        for j in range(len(names)):
            axis.text(j, i, f"{share[i, j]:.2f}\n({int(matrix[i, j])})", ha="center", va="center", fontsize=7,
                      color="white" if share[i, j] > 0.5 else "black")
    figure.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(figure)


def render_examples(path, records, predictions, names):
    path.parent.mkdir(parents=True, exist_ok=True)
    chosen = []
    for c in range(1, len(names)):
        areas = [r["counts"][c] for r in records]
        best = int(np.argmax(areas))
        if areas[best] and best not in chosen:
            chosen.append(best)
    normal = next((i for i, r in enumerate(records) if not r["present"].any()), None)
    if normal is not None:
        chosen.append(normal)
    cmap = ListedColormap(PALETTE[: len(names)] / 255.0)
    figure, axes = plt.subplots(len(chosen), 4, figsize=(12, 3 * len(chosen)), squeeze=False)
    for row, index in enumerate(chosen):
        record = records[index]
        panels = (("RGB", record["rgb"], {}), ("IR", record["ir"], {"cmap": "inferno"}),
                  ("Ground truth", record["mask"], {"cmap": cmap, "vmin": -0.5, "vmax": len(names) - 0.5}),
                  ("Prediction", predictions[index], {"cmap": cmap, "vmin": -0.5, "vmax": len(names) - 0.5}))
        for axis, (title, image, options) in zip(axes[row], panels):
            axis.imshow(image, interpolation="nearest", **options)
            axis.set_title(f"{title} {record['id']}", fontsize=8)
            axis.axis("off")
    figure.legend(handles=[Patch(color=PALETTE[i] / 255.0, label=n) for i, n in enumerate(names)],
                  loc="lower center", ncol=min(6, len(names)))
    figure.tight_layout(rect=(0, 0.6 / (3 * len(chosen)), 1, 1))
    figure.savefig(path, dpi=150)
    plt.close(figure)


def markdown_table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines) + "\n"


def write_table(base, headers, rows):
    with base.with_suffix(".csv").open("w", newline="", encoding="utf-8") as handle:
        csv.writer(handle).writerows([headers, *rows])
    base.with_suffix(".md").write_text(markdown_table(headers, rows), encoding="utf-8")


def mean_std(values):
    valid = [v for v in values if v is not None and math.isfinite(v)]
    if not valid:
        return "n/a"
    return f"{np.mean(valid):.4f} ± {np.std(valid, ddof=1) if len(valid) > 1 else 0.0:.4f}"


def write_report(cfg, results, split, names, out):
    overall_rows = [[k, mean_std([r["overall"][k] for r in results])] for k in results[0]["overall"]]
    overall_rows += [[k, mean_std([r["costs"][k] for r in results])] for k in results[0]["costs"]]
    write_table(out / "summary_overall", ["metric", "mean ± std"], overall_rows)
    class_rows = [[n, *[mean_std([r["per_class"][n][k] for r in results]) for k in CLASS_METRICS]] for n in names[1:]]
    write_table(out / "per_class", ["class", *CLASS_METRICS], class_rows)
    def fusion_description(result):
        calibration = result["fusion_calibration"]
        temperature = calibration["effective_temperature"]
        temperature_text = f"{temperature:.4g}" if temperature is not None else "n/a"
        return (f"seed {result['seed']}: convex calibrated (wRGB={calibration['effective_rgb_weight']:.3f}, "
                f"T_eff={temperature_text}, val NLL={calibration['validation_weighted_nll']:.4f})")

    fusion = ", ".join(fusion_description(result) for result in results)
    stats_headers = ["part", *next(iter(split["stats"].values())).keys()]
    report = [
        "# Багатокласова сегментація дефектів: supervised, late fusion (RGB + IR)", "",
        f"- Режим: {cfg.run_mode}; сіди: {[r['seed'] for r in results]}; класи: {names[1:]}.",
        f"- Спліт: {split['source']} (спільний для всіх сідів).",
        f"- Параметри пізнього злиття підібрано за multinomial log-loss на val: {fusion}.",
        f"- Калібрування: multinomial logits + softmax; спільні невід’ємні коефіцієнти RGB/IR і class-specific intercept; L2={cfg.calibration_l2}, підбір тільки на val.",
        *[f"- УВАГА: {w}." for w in split["warnings"]],
        "", "## Спліт", "",
        markdown_table(stats_headers, [[p, *v.values()] for p, v in split["stats"].items()]),
        "## Загальні метрики", "", markdown_table(["metric", "mean ± std"], overall_rows),
        "## По класах", "", markdown_table(["class", *CLASS_METRICS], class_rows),
        "## Як читати", "",
        "- `pixel_accuracy` майже повністю визначається фоном: порівнюйте з `pixel_accuracy_all_background`.",
        "- Головні показники: `pixel_miou_defects`, `pixel_macro_f1`, `pixel_map`, `image_macro_f1`.",
        "- `defect_type_pixel_accuracy`: чи правильно визначено тип на пікселях, де дефект справді є.",
        "- `image_dominant_*`: один клас на кадр (дефект з найбільшою площею або без дефекту).",
        "- `image_exact_match_accuracy`: у кадрі правильно визначено весь набір типів дефектів.",
        "- `binary_*`: дефект / не дефект. Ці числа не порівнюються напряму зі старим бінарним прогоном, "
        "бо набір класів і спліт інші.",
        "- ± відображає мінливість між сідами за фіксованого спліту.",
    ]
    if cfg.run_mode != "FULL":
        report.append(f"- Режим {cfg.run_mode} лише для перевірки: висновків про якість не робити.")
    (out / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n" + markdown_table(["metric", "mean ± std"], overall_rows))
    short = ("pixel_iou", "pixel_f1", "pixel_ap", "image_f1", "image_auroc")
    print(markdown_table(["class", *short], [[r[0], *[r[1 + CLASS_METRICS.index(k)] for k in short]] for r in class_rows]))


def archive_and_download(out):
    archive = out.parent / f"{out.name}.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as handle:
        for path in sorted(out.rglob("*")):
            if path.is_file() and path.suffix != ".pt":  # weights are large; take them from the output folder
                handle.write(path, Path(out.name) / path.relative_to(out))
    print(f"Archive: {archive}\nWeights: {out / 'weights'}")
    try:
        from google.colab import files

        files.download(str(archive))
    except Exception as error:
        print(f"Automatic download skipped ({type(error).__name__}).")


# ---------------------------------------------------------------- inference on new frames


@torch.no_grad()
def run_prediction(folder, weights, out):
    checkpoint = torch.load(weights, map_location=DEVICE, weights_only=True)
    saved = checkpoint["config"]
    cfg = Config(**{k: tuple(v) if isinstance(v, list) else v for k, v in saved.items()})
    names = checkpoint["class_names"]
    networks = {}
    for modality in MODALITIES:
        network = SegmentationNet(cfg.encoder, CHANNELS[modality], len(names), False).to(DEVICE)
        network.load_state_dict(checkpoint["state_dicts"][modality])
        networks[modality] = network.eval()
    root = find_dataset_root(folder, ("RGB", "IR"))
    if root is None:
        raise FileNotFoundError(f"RGB and IR folders not found under {folder}")
    rgb_files, ir_files = index_by_stem(root / "RGB"), index_by_stem(root / "IR")
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for stem in sorted(set(rgb_files) & set(ir_files)):
        rgb_image, rgb, _, ir = load_pair(rgb_files[stem], ir_files[stem], cfg)
        record = {"rgb": rgb, "ir": ir, "mask": np.zeros(ir.shape, dtype=np.uint8)}
        batch = to_device({k: v.unsqueeze(0) for k, v in PairDataset([record])[0].items()})
        if checkpoint.get("calibration"):
            logits = [branch_logits(networks[m], batch[m]) for m in MODALITIES]
            probabilities = smooth(calibrated_fusion_logits(logits[0], logits[1], checkpoint["calibration"]).softmax(1),
                                   cfg.smooth_sigma).cpu().numpy()[0]
        else:
            parts = [branch_probabilities(networks[m], batch[m], cfg).cpu().numpy()[0] for m in MODALITIES]
            probabilities = fuse(*parts, checkpoint["method"], checkpoint["weight"])
        mask = probabilities.argmax(0).astype(np.uint8)
        counts = np.bincount(mask.ravel(), minlength=len(names))
        found = [names[c] for c in range(1, len(names)) if counts[c] >= cfg.min_class_pixels]
        dominant = dominant_class(counts, cfg.min_class_pixels)
        rows.append([stem, names[dominant] if dominant else "no defect", " ".join(found),
                     *[f"{counts[c] / mask.size:.5f}" for c in range(1, len(names))],
                     *[f"{probabilities[c].max():.4f}" for c in range(1, len(names))]])
        color = Image.fromarray(PALETTE[mask]).resize(rgb_image.size, Image.Resampling.NEAREST)
        overlay = Image.blend(rgb_image, color, 0.5)
        region = Image.fromarray(((mask > 0) * 255).astype(np.uint8)).resize(rgb_image.size, Image.Resampling.NEAREST)
        Image.composite(overlay, rgb_image, region).save(out / f"{stem}_overlay.png")
    headers = ["id", "main_defect", "detected", *[f"area_{n}" for n in names[1:]], *[f"score_{n}" for n in names[1:]]]
    write_table(out / "predictions", headers, rows)
    write_json(out / "legend.json", {n: PALETTE[i].tolist() for i, n in enumerate(names)})
    print(f"{len(rows)} frames -> {out}")


# ---------------------------------------------------------------- entry point


def parse_config():
    parser = argparse.ArgumentParser(description="Multi-class RGB+IR defect segmentation, supervised late fusion")
    parser.add_argument("--mode", default="FULL", type=str.upper, choices=("CHECK", "SMOKE", "DEV", "FULL"))
    parser.add_argument("--classes", nargs="+", type=int, help="mask values to use as classes (default: all non-zero)")
    parser.add_argument("--class-names", help='e.g. "1=crack,2=spalling,3=moisture"')
    parser.add_argument("--seeds", nargs="+", type=int)
    for name, kind in (("epochs", int), ("patience", int), ("batch-size", int), ("img-size", int),
                       ("train-crop-size", int), ("num-workers", int),
                       ("calibration-max-pixels-per-class", int), ("calibration-max-iter", int),
                       ("calibration-l2", float)):
        parser.add_argument(f"--{name}", type=kind)
    for name in ("data-dir", "work-dir", "output-dir", "source", "blacklist", "ir-norm"):
        parser.add_argument(f"--{name}")
    parser.add_argument("--no-pretrained", dest="pretrained", action="store_false", default=None)
    parser.add_argument("--force", action="store_true", help="retrain even if a result already exists")
    parser.add_argument("--predict", metavar="FOLDER", help="folder with RGB/ and IR/ to classify")
    parser.add_argument("--weights", help="checkpoint .pt for --predict")
    args = parser.parse_args()
    skip = {"mode", "force", "predict", "weights"}
    overrides = {k: tuple(v) if isinstance(v, list) else v
                 for k, v in vars(args).items() if k not in skip and v is not None}
    preset = {"SMOKE": {"epochs": 1, "seeds": (42,)}, "DEV": {"epochs": 5, "seeds": (42,)}}.get(args.mode, {})
    cfg = replace(Config(), run_mode=args.mode, **{**preset, **overrides})
    if not cfg.output_dir:
        cfg = replace(cfg, output_dir=str(Path(cfg.work_dir) / "multiclass_outputs"))
    if cfg.img_size < 64 or cfg.img_size % 32:
        parser.error("img_size must be a multiple of 32 and at least 64")
    if cfg.train_crop_size < 64 or cfg.train_crop_size % 32 or cfg.train_crop_size > cfg.img_size:
        parser.error("train_crop_size must be a multiple of 32, at least 64, and no larger than img_size")
    if cfg.calibration_max_pixels_per_class < 1 or cfg.calibration_max_iter < 1 or cfg.calibration_l2 <= 0:
        parser.error("calibration limits must be positive and calibration_l2 must be greater than zero")
    if args.predict and not args.weights:
        parser.error("--predict needs --weights")
    return cfg, args


def main():
    cfg, args = parse_config()
    if args.predict:
        run_prediction(args.predict, args.weights, Path(cfg.output_dir) / "predictions")
        return
    if DEVICE.type != "cuda" and cfg.run_mode in ("DEV", "FULL"):
        raise RuntimeError("A GPU runtime is required for DEV and FULL modes")
    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    set_seed(cfg.split_seed)
    print("Loading the dataset", flush=True)
    root = obtain_dataset(cfg)
    records = load_records(root, cfg)
    values, names = resolve_classes(records, cfg)
    cluster_scenes(records, cfg)
    split = build_splits(records, cfg, names, read_official_split(root, records))
    write_json(out / "split.json", {**split, "class_values": values, "class_names": names})
    if cfg.run_mode == "CHECK":
        print(f"CHECK finished: {out / 'split.json'}")
        return
    lookup = {r["id"]: r for r in records}
    code_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    hyperparameters = {k: v for k, v in asdict(cfg).items()
                       if k not in ("work_dir", "output_dir", "data_dir", "seeds", "num_workers", "run_mode")}
    results = []
    for seed in cfg.seeds:
        identity = json.dumps([hyperparameters, seed, split["sha256"], values, code_hash], sort_keys=True)
        stem = f"supervised_late_seed{seed}_{hashlib.sha256(identity.encode()).hexdigest()[:12]}"
        cached = out / "results" / f"{stem}.json"
        if cached.exists() and (out / "weights" / f"{stem}.pt").exists() and not args.force:
            print(f"seed {seed}: cached", flush=True)
            result = json.loads(cached.read_text(encoding="utf-8"))
        else:
            print(f"seed {seed}", flush=True)
            result = execute_run(cfg, seed, lookup, split, values, names, out, stem)
        results.append(result)
    write_report(cfg, results, split, names, out)
    archive_and_download(out)
    print("Done")


if __name__ == "__main__":
    main()

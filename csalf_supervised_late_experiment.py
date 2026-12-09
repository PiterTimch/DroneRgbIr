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


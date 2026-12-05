from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from thermal_audit.config import Settings
from thermal_audit.detectors.factory import DetectorFactory
from thermal_audit.detectors.supervised_pt import SupervisedPtDetector


class DummyModel(nn.Module):
    def forward(self,x):
        mask=torch.zeros((x.shape[0],1,*x.shape[-2:]),device=x.device)
        mask[:,:,20:40,20:40]=.9
        return mask


def test_supervised_detector_contract(image_pair_bytes):
    settings=Settings(model_type="supervised_pt",min_zone_px=5)
    detector=SupervisedPtDetector(settings,model=DummyModel())
    result=detector.predict(*image_pair_bytes,"fixture")
    assert result.amap_ir.shape==(256,256)
    assert result.mask_ir.dtype==bool
    assert result.quant_metrics.thermal_zones_count==1
    assert result.panel_png_bytes.startswith(b"\x89PNG")


def test_pt_full_module_checkpoint_loads(tmp_path:Path):
    weight=tmp_path/"dummy.pt"; torch.save(DummyModel(),weight)
    detector=SupervisedPtDetector(Settings(supervised_weights_path=weight))
    assert isinstance(detector.model,DummyModel)


def test_factory_selects_supervised(monkeypatch):
    monkeypatch.setattr(SupervisedPtDetector,"_load_model",lambda self,path:DummyModel())
    settings=Settings(model_type="supervised_pt")
    assert isinstance(DetectorFactory.create(settings),SupervisedPtDetector)

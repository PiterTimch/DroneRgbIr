from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage

from thermal_audit.config import Settings
from thermal_audit.detectors.base import build_metrics, region_mask
from thermal_audit.domain.interfaces import BaseDetector
from thermal_audit.domain.models import AnalysisResult
from thermal_audit.preprocessing.image_loader import load_image_pair
from thermal_audit.visualization.panel_renderer import PanelRenderer


class _WideResNetFeatures(nn.Module):
    def __init__(self):
        super().__init__()
        from torchvision.models import Wide_ResNet50_2_Weights, wide_resnet50_2
        model = wide_resnet50_2(weights=Wide_ResNet50_2_Weights.IMAGENET1K_V1)
        self.stem = nn.Sequential(model.conv1, model.bn1, model.relu, model.maxpool, model.layer1)
        self.layer2, self.layer3 = model.layer2, model.layer3
        for parameter in self.parameters(): parameter.requires_grad_(False)

    def forward(self, x):
        x=self.stem(x); l2=self.layer2(x); l3=self.layer3(l2)
        l2=F.avg_pool2d(l2,3,1,1); l3=F.interpolate(F.avg_pool2d(l3,3,1,1),size=l2.shape[-2:],mode="bilinear",align_corners=False)
        f=torch.cat([l2,l3],1); b,c,h,w=f.shape
        return F.adaptive_avg_pool1d(f.permute(0,2,3,1).reshape(b*h*w,1,c),192).squeeze(1), h, w


class PatchCoreDetector(BaseDetector):
    """PatchCore inference using pretrained WRN features and persisted modality banks."""
    def __init__(self, settings: Settings, extractor: nn.Module | None = None, checkpoint_path: Path | None = None,
                 checkpoint: dict | None = None):
        self.settings=settings
        self.device=torch.device(("cuda" if torch.cuda.is_available() else "cpu") if settings.device=="auto" else settings.device)
        path=checkpoint_path or settings.patchcore_weights_path
        self.weights_path=path
        if not path.exists(): raise FileNotFoundError(f"PatchCore memory bank відсутній: {path}. Підготуйте checkpoint з версією 2.")
        checkpoint=checkpoint if checkpoint is not None else torch.load(path,map_location="cpu",weights_only=False)
        if checkpoint.get("version") != 2 or not all(k in checkpoint.get("banks",{}) for k in ("rgb","ir")):
            raise ValueError("Несумісний PatchCore checkpoint: очікується version=2 та банки rgb/ir.")
        self.banks={k:v.to(self.device) for k,v in checkpoint["banks"].items()}
        self.thresholds=checkpoint.get("thr",{})
        self.extractor=(extractor or _WideResNetFeatures()).to(self.device).eval()
        self.renderer=PanelRenderer()

    def _map(self, tensor, bank):
        features,h,w=self.extractor(tensor)
        distances=torch.cdist(features,bank).min(1).values.reshape(1,1,h,w)
        amap=F.interpolate(distances,size=self.settings.img_size,mode="bilinear",align_corners=False)[0,0].cpu().numpy()
        return ndimage.gaussian_filter(amap,sigma=4)

    def predict(self,rgb_bytes:bytes,ir_bytes:bytes,sample_id:str)->AnalysisResult:
        rgb,ir=load_image_pair(rgb_bytes,ir_bytes,self.settings.img_size)
        mean=np.array([.485,.456,.406],dtype=np.float32); std=np.array([.229,.224,.225],dtype=np.float32)
        def tensor(image):
            if image.ndim==2: image=np.repeat(image[...,None],3,2)
            return torch.from_numpy((image-mean)/std).permute(2,0,1).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            amap_rgb=self._map(tensor(rgb),self.banks["rgb"]); amap_ir=self._map(tensor(ir),self.banks["ir"])
        ir_thr=float(self.thresholds.get("ir",{}).get("pix",self.settings.pixel_threshold))
        rgb_thr=float(self.thresholds.get("rgb",{}).get("pix",self.settings.pixel_threshold))
        mask_ir,_=region_mask(amap_ir,ir_thr,self.settings.min_zone_px); mask_rgb,_=region_mask(amap_rgb,rgb_thr,self.settings.min_zone_px)
        metrics=build_metrics(ir,amap_ir,amap_rgb,mask_ir,mask_rgb,ir_thr,rgb_thr,float(self.thresholds.get("ir",{}).get("img",1)),float(self.thresholds.get("rgb",{}).get("img",1)),self.settings.min_zone_px,{k:int(v.shape[0]) for k,v in self.banks.items()})
        panel=self.renderer.render(sample_id,rgb,ir,amap_ir,mask_ir,amap_rgb,mask_rgb,metrics.thermal_defect_area_percent,metrics.visual_defect_area_percent,ir_thr,rgb_thr)
        return AnalysisResult.create(sample_id=sample_id,amap_ir=amap_ir,amap_rgb=amap_rgb,mask_ir=mask_ir,mask_rgb=mask_rgb,quant_metrics=metrics,panel_png_bytes=panel)

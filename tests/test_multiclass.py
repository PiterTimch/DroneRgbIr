import torch
import torch.nn as nn

import thermal_audit.detectors.supervised_late_arch as late_arch


class TinyBranch(nn.Module):
    def __init__(self, name, channels, classes):
        super().__init__()
        self.head = nn.Conv2d(channels, classes, 1)

    def forward(self, x):
        return self.head(x)


def test_multiclass_checkpoint_restores_two_branches_and_fuses(monkeypatch):
    monkeypatch.setattr(late_arch, "MultiClassSegmentationNet", TinyBranch)
    rgb = TinyBranch("test", 3, 3)
    ir = TinyBranch("test", 1, 3)
    checkpoint = {
        "config": {"encoder": "test", "img_size": 64, "ir_norm": "minmax_frame", "smooth_sigma": 0},
        "class_values": [1, 2],
        "class_names": ["background", "class_1", "class_2"],
        "method": "mean",
        "weight": .75,
        "state_dicts": {"rgb": rgb.state_dict(), "ir": ir.state_dict()},
    }
    model = late_arch.MultiClassLateFusion(checkpoint).eval()
    with torch.inference_mode():
        probabilities = model.probabilities(torch.zeros(1, 3, 64, 64), torch.zeros(1, 1, 64, 64))
    assert probabilities.shape == (1, 3, 64, 64)
    assert torch.allclose(probabilities.sum(1), torch.ones(1, 64, 64), atol=1e-5)


def test_multiclass_checkpoint_applies_convex_calibrator(monkeypatch):
    monkeypatch.setattr(late_arch, "MultiClassSegmentationNet", TinyBranch)
    rgb = TinyBranch("test", 3, 3)
    ir = TinyBranch("test", 1, 3)
    checkpoint = {
        "config": {"encoder": "test", "img_size": 64, "smooth_sigma": 0},
        "class_values": [1, 2],
        "class_names": ["background", "class_1", "class_2"],
        "method": "convex_calibrated",
        "calibration": {"type": "convex_multinomial_logit", "bias": [0, 0, 0],
                        "rgb_slopes": [.8], "ir_slopes": [.2]},
        "state_dicts": {"rgb": rgb.state_dict(), "ir": ir.state_dict()},
    }
    model = late_arch.MultiClassLateFusion(checkpoint).eval()
    with torch.inference_mode():
        probabilities = model.probabilities(torch.zeros(1, 3, 64, 64), torch.zeros(1, 1, 64, 64))
    assert probabilities.shape == (1, 3, 64, 64)
    assert torch.allclose(probabilities.sum(1), torch.ones(1, 64, 64), atol=1e-5)

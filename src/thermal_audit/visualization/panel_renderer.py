from io import BytesIO

import matplotlib
matplotlib.use("Agg")
import numpy as np
from matplotlib.figure import Figure


class PanelRenderer:
    def render(self, sample_id, rgb, ir, amap_ir, mask_ir, amap_rgb, mask_rgb,
               area_ir, area_rgb, ir_threshold=.5, rgb_threshold=.5) -> bytes:
        hot, inferno = matplotlib.colormaps["hot"], matplotlib.colormaps["inferno"]
        def overlay(base, amap, threshold):
            norm = np.clip(amap / max(2 * threshold, 1e-6), 0, 1)
            alpha = (.65 * norm)[..., None]
            return np.clip(base * (1-alpha) + hot(norm)[..., :3] * alpha, 0, 1)
        ir_view = inferno(ir)[..., :3]
        fig = Figure(figsize=(15.2, 3.8))
        axes = fig.subplots(1, 4)
        for ax, image, title in zip(axes, (rgb, ir_view, overlay(ir_view, amap_ir, ir_threshold), overlay(rgb, amap_rgb, rgb_threshold)),
            (f"RGB ({sample_id})", "IR термограма", f"Відхилення IR ({area_ir:.2f}%)", f"Відхилення RGB ({area_rgb:.2f}%)")):
            ax.imshow(image); ax.set_title(title, fontsize=8); ax.axis("off")
        if mask_ir.any(): axes[2].contour(mask_ir.astype(float), levels=[.5], colors="cyan", linewidths=.8)
        if mask_rgb.any(): axes[3].contour(mask_rgb.astype(float), levels=[.5], colors="cyan", linewidths=.8)
        fig.tight_layout()
        out = BytesIO(); fig.savefig(out, format="png", dpi=140, bbox_inches="tight"); fig.clear()
        return out.getvalue()

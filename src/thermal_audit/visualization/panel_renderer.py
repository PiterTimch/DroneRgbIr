from io import BytesIO

import matplotlib
matplotlib.use("Agg")
import numpy as np
from matplotlib.figure import Figure


class PanelRenderer:
    def render_multiclass(self, sample_id, rgb, ir, class_map, class_names) -> bytes:
        palette = np.asarray([(0, 0, 0), (230, 25, 75), (60, 180, 75), (255, 225, 25),
                              (0, 130, 200), (245, 130, 48), (145, 30, 180), (70, 240, 240)], dtype=np.float32) / 255
        colors = palette[class_map % len(palette)]
        selected = class_map > 0
        overlay = np.where(selected[..., None], .48 * rgb + .52 * colors, rgb)
        fig = Figure(figsize=(13.5, 4.2))
        axes = fig.subplots(1, 3)
        axes[0].imshow(rgb); axes[0].set_title(f"RGB ({sample_id})", fontsize=9)
        axes[1].imshow(ir, cmap="inferno"); axes[1].set_title("IR (нормована інтенсивність)", fontsize=9)
        axes[2].imshow(overlay); axes[2].set_title("Сегментація класів", fontsize=9)
        for axis in axes:
            axis.axis("off")
        present = [f"{index}: {name}" for index, name in enumerate(class_names) if index > 0 and (class_map == index).any()]
        if present:
            fig.text(.5, .02, "   |   ".join(present), ha="center", fontsize=8)
        fig.tight_layout(rect=(0, .06, 1, 1))
        out = BytesIO(); fig.savefig(out, format="png", dpi=140, bbox_inches="tight"); fig.clear()
        return out.getvalue()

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

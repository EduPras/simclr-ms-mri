#!/usr/bin/env python3
"""Generate 300-DPI pure-black radiological hero figures, MRI slice crops, and TikZ diagrams."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from collections import deque
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = REPO_ROOT / "docs" / "figures"
TIKZ_DIR = FIG_DIR / "tikz"
ASSET_DIR = FIG_DIR / "assets"

BG_RGB = (11, 15, 25)  # #0B0F19 pure radiological black
BG_HEX = "#0B0F19"

SRC_MODALITY_IMG = Path(
    "/home/pras/.gemini/antigravity-cli/brain/a44668a4-fd19-445f-8c03-493924895413/scratch/nb_figs/01_cell6_img1.png"
)
SRC_BRATS_EVOL_IMG = Path(
    "/home/pras/.gemini/antigravity-cli/brain/a44668a4-fd19-445f-8c03-493924895413/scratch/brats_results/phase_a_vs_b_evolution_fold0.png"
)
SRC_RESNET_EVOL_IMG = Path(
    "/home/pras/.gemini/antigravity-cli/brain/a44668a4-fd19-445f-8c03-493924895413/scratch/v2_results/v2_evolution_comparison.png"
)


def detect_panel_boxes(img: Image.Image) -> List[Tuple[int, int, int, int]]:
    """Dynamically detect non-dark horizontal MRI panels below the figure title."""
    arr = np.asarray(img.convert("RGB"))
    is_non_dark = arr.max(axis=2) > 45
    y_start = int(arr.shape[0] * 0.22)
    row_active = is_non_dark[y_start:, :].any(axis=1)
    col_active = is_non_dark[y_start:, :].any(axis=0)
    ys = np.where(row_active)[0] + y_start
    if len(ys) == 0:
        return []
    y0, y1 = int(ys[0]), int(ys[-1]) + 1

    boxes: List[Tuple[int, int, int, int]] = []
    in_span = False
    sx = 0
    for x in range(len(col_active)):
        if col_active[x] and not in_span:
            sx = x
            in_span = True
        elif not col_active[x] and in_span:
            if x - sx > 50:
                boxes.append((sx, y0, x, y1))
            in_span = False
    if in_span and len(col_active) - sx > 50:
        boxes.append((sx, y0, len(col_active), y1))
    return boxes


def floodfill_exterior_background(
    panel: Image.Image,
    bg_rgb: Tuple[int, int, int] = BG_RGB,
    tol: int = 2,
) -> Tuple[np.ndarray, np.ndarray]:
    """Perimeter 4-connected BFS flood-fill turning flat gray air outside the skull to pure black."""
    arr = np.asarray(panel.convert("RGB")).copy()
    h, w, _ = arr.shape
    arr_i = arr.astype(np.int16)

    # Sample flat zero-air background intensity from extreme corners
    corners = np.array([arr_i[1, 1], arr_i[1, w - 2], arr_i[h - 2, 1], arr_i[h - 2, w - 2]])
    ref = np.median(corners, axis=0)

    is_bg = np.zeros((h, w), dtype=bool)
    visited = np.zeros((h, w), dtype=bool)
    q: deque[Tuple[int, int]] = deque()

    def _matches_air(y: int, x: int) -> bool:
        px = arr_i[y, x]
        is_neutral = (px.max() - px.min()) <= 4
        close_to_ref = np.abs(px - ref).max() <= tol
        return is_neutral and close_to_ref

    for x in range(w):
        for y in (0, h - 1):
            if not visited[y, x] and _matches_air(y, x):
                visited[y, x] = True
                is_bg[y, x] = True
                q.append((y, x))
    for y in range(h):
        for x in (0, w - 1):
            if not visited[y, x] and _matches_air(y, x):
                visited[y, x] = True
                is_bg[y, x] = True
                q.append((y, x))

    while q:
        cy, cx = q.popleft()
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx]:
                visited[ny, nx] = True
                if _matches_air(ny, nx):
                    is_bg[ny, nx] = True
                    q.append((ny, nx))

    arr[is_bg] = bg_rgb
    return arr, ~is_bg


def stretch_grayscale_foreground(arr: np.ndarray, fg_mask: np.ndarray) -> np.ndarray:
    """Apply clean contrast windowing to brain foreground voxels without touching air."""
    if not np.any(fg_mask):
        return arr
    out = arr.copy()
    gray = arr[..., 0].astype(np.float32)
    vals = gray[fg_mask]
    lo, hi = np.percentile(vals, [1.0, 99.6])
    if hi > lo + 5.0:
        scaled = np.clip((gray - lo) / (hi - lo), 0.0, 1.0)
        u8 = np.clip(scaled * 238.0 + 14.0, 0, 255).astype(np.uint8)
        for ch in range(3):
            out[..., ch] = np.where(fg_mask, u8, out[..., ch])
    return out


def extract_clean_aligned_panels(
    src_path: Path,
    contrast_stretch_indices: Sequence[int],
    pad: int = 12,
) -> List[Image.Image]:
    """Extract, flood-fill to pure black, contrast-enhance, and tightly crop aligned panels."""
    src = Image.open(src_path)
    boxes = detect_panel_boxes(src)
    cleaned_arrays: List[np.ndarray] = []
    fg_union: np.ndarray | None = None

    for idx, box in enumerate(boxes):
        arr, fg_mask = floodfill_exterior_background(src.crop(box), bg_rgb=BG_RGB)
        if idx in contrast_stretch_indices:
            arr = stretch_grayscale_foreground(arr, fg_mask)
        cleaned_arrays.append(arr)
        fg_union = fg_mask if fg_union is None else (fg_union | fg_mask)

    assert fg_union is not None and np.any(fg_union), f"No brain foreground found in {src_path}"
    ys, xs = np.where(fg_union)
    h, w = fg_union.shape
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(h, int(ys.max()) + 1 + pad)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(w, int(xs.max()) + 1 + pad)

    return [Image.fromarray(arr[y0:y1, x0:x1]) for arr in cleaned_arrays]


def ensure_real_mri_assets() -> Dict[str, Image.Image]:
    """Build clean pure-black MRI slice assets in docs/figures/assets/ and return panels."""
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    assets: Dict[str, Image.Image] = {}

    if SRC_MODALITY_IMG.exists():
        # Panels 0..3 are pure grayscale modalities; panel 4 has Rater 1/2 color contours
        mod_panels = extract_clean_aligned_panels(SRC_MODALITY_IMG, contrast_stretch_indices=(0, 1, 2, 3), pad=10)
        for name, im in zip(["flair", "mprage", "t2w", "pdw", "raters"], mod_panels):
            assets[name] = im
            if name != "raters":
                im.save(ASSET_DIR / f"{name}.png")

    evol_src = SRC_BRATS_EVOL_IMG if SRC_BRATS_EVOL_IMG.exists() else SRC_RESNET_EVOL_IMG
    if evol_src.exists():
        # Panel 1 (t2 FLAIR) is pure grayscale; panels 0,2,3,4 have lesion color overlays
        ev_panels = extract_clean_aligned_panels(evol_src, contrast_stretch_indices=(1,), pad=12)
        names = ["visit_t1_mask", "visit_t2_flair", "gt_evolution", "phase_a_evol", "pred_evolution"]
        for name, im in zip(names, ev_panels):
            assets[name] = im
            if name in ("visit_t1_mask", "visit_t2_flair", "gt_evolution", "pred_evolution"):
                im.save(ASSET_DIR / f"{name}.png")

    # Right-hemisphere periventricular lesion crop for Fig 2 (SimCLR 64^3 patch pairs)
    if "visit_t1_mask" in assets and "visit_t2_flair" in assets:
        w, h = assets["visit_t1_mask"].size
        side = int(min(w, h) * 0.44)
        cx, cy = int(w * 0.63), int(h * 0.49)
        patch_box = (max(0, cx - side // 2), max(0, cy - side // 2), min(w, cx + side // 2), min(h, cy + side // 2))
        assets["visit_t1_mask"].crop(patch_box).save(ASSET_DIR / "patch_t1.png")
        assets["visit_t2_flair"].crop(patch_box).save(ASSET_DIR / "patch_t2.png")

    return assets


def generate_hero_figures(assets: Dict[str, Image.Image]) -> None:
    """Render 3 high-contrast 300-DPI hero hook images for README.md."""
    plt.rcParams.update({"font.family": "DejaVu Sans"})

    # 1. Hero Left: 4 Co-Registered 3D MRI Sequences (2x2 Grid, ~1650x1650 @ 300 DPI)
    fig, axes = plt.subplots(2, 2, figsize=(5.5, 5.6), facecolor=BG_HEX)
    fig.suptitle(
        "1. Four Co-Registered 3D MRI Sequences",
        color="white",
        fontsize=12.5,
        fontweight="bold",
        y=0.965,
    )
    fig.text(
        0.5,
        0.915,
        "Same patient & axial slice (1 mm³ MNI space) · each channel highlights different tissue",
        color="#94A3B8",
        fontsize=8.3,
        ha="center",
    )
    items = [
        ("flair", "FLAIR", "MS plaques appear bright white"),
        ("mprage", "MPRAGE (T1-w)", "Brain structure & dark T1 holes"),
        ("t2w", "T2-w", "Edema & fluid inflammation"),
        ("pdw", "PD-w", "Proton-density tissue border"),
    ]
    for ax, (key, title, sub) in zip(axes.flat, items):
        ax.set_facecolor(BG_HEX)
        ax.imshow(assets[key])
        ax.set_title(f"{title}\n", color="#F8FAFC", fontsize=9.8, fontweight="bold", pad=8)
        ax.text(0.5, 1.015, sub, color="#94A3B8", fontsize=7.6, ha="center", va="bottom", transform=ax.transAxes)
        for sp in ax.spines.values():
            sp.set_edgecolor("#1E293B")
            sp.set_linewidth(1.0)
        ax.set_xticks([])
        ax.set_yticks([])
    plt.subplots_adjust(left=0.04, right=0.96, top=0.82, bottom=0.04, wspace=0.10, hspace=0.26)
    fig.savefig(FIG_DIR / "hero_modalities.png", dpi=300, facecolor=BG_HEX, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)

    # 2. Hero Right: Longitudinal Visit Pair & Expert Disagreement (~1700x1700 @ 300 DPI)
    fig = plt.figure(figsize=(5.8, 5.8), facecolor=BG_HEX)
    fig.suptitle(
        "2. Tracking Plaque Change Across Visits",
        color="white",
        fontsize=12.5,
        fontweight="bold",
        y=0.965,
    )
    fig.text(
        0.5,
        0.915,
        "Visit t1 vs. Visit t2 (training01) · two human experts agree at 0.734 Dice",
        color="#94A3B8",
        fontsize=8.0,
        ha="center",
    )
    gs = fig.add_gridspec(2, 2, height_ratios=[1.55, 1.0], left=0.04, right=0.96, top=0.84, bottom=0.07, wspace=0.10, hspace=0.22)

    ax_t1 = fig.add_subplot(gs[0, 0])
    ax_t1.set_facecolor(BG_HEX)
    ax_t1.imshow(assets["visit_t1_mask"])
    ax_t1.set_title("Visit 1 (Baseline Mask)", color="#38BDF8", fontsize=9.5, fontweight="bold", pad=6)
    ax_t1.set_xticks([])
    ax_t1.set_yticks([])

    ax_raters = fig.add_subplot(gs[0, 1])
    ax_raters.set_facecolor(BG_HEX)
    ax_raters.imshow(assets["raters"])
    ax_raters.set_title("Visit 2 (Rater 1 Red vs. Rater 2 Green)", color="#F8FAFC", fontsize=8.8, fontweight="bold", pad=6)
    ax_raters.set_xticks([])
    ax_raters.set_yticks([])

    # Zoomed crops of subtle right-hemisphere periventricular plaques
    w, h = assets["visit_t1_mask"].size
    zw0, zw1 = int(w * 0.45), int(w * 0.88)
    zh0, zh1 = int(h * 0.30), int(h * 0.68)
    # Use matching proportions on raters panel (aligned 273x300 vs 408x472 aspect)
    rw, rh = assets["raters"].size
    rzw0, rzw1 = int(rw * 0.45), int(rw * 0.88)
    rzh0, rzh1 = int(rh * 0.30), int(rh * 0.68)

    for ax in (ax_t1,):
        rect = patches.Rectangle((zw0, zh0), zw1 - zw0, zh1 - zh0, linewidth=1.2, edgecolor="#F59E0B", facecolor="none", linestyle="--")
        ax.add_patch(rect)
    rect_r = patches.Rectangle((rzw0, rzh0), rzw1 - rzw0, rzh1 - rzh0, linewidth=1.2, edgecolor="#F59E0B", facecolor="none", linestyle="--")
    ax_raters.add_patch(rect_r)

    ax_z1 = fig.add_subplot(gs[1, 0])
    ax_z1.set_facecolor(BG_HEX)
    ax_z1.imshow(assets["visit_t1_mask"].crop((zw0, zh0, zw1, zh1)))
    ax_z1.set_title("Zoomed Visit 1 Lesion Region", color="#F59E0B", fontsize=8.5, fontweight="bold", pad=4)
    ax_z1.set_xticks([])
    ax_z1.set_yticks([])

    ax_z2 = fig.add_subplot(gs[1, 1])
    ax_z2.set_facecolor(BG_HEX)
    ax_z2.imshow(assets["raters"].crop((rzw0, rzh0, rzw1, rzh1)))
    ax_z2.set_title("Zoomed Rater 1 vs. Rater 2 Borders", color="#F59E0B", fontsize=8.5, fontweight="bold", pad=4)
    ax_z2.set_xticks([])
    ax_z2.set_yticks([])

    for sp_ax in (ax_t1, ax_raters, ax_z1, ax_z2):
        edge = "#F59E0B" if sp_ax in (ax_z1, ax_z2) else "#1E293B"
        for sp in sp_ax.spines.values():
            sp.set_edgecolor(edge)
            sp.set_linewidth(1.1)

    fig.text(
        0.5,
        0.02,
        "Only 5 patients have expert masks (4 train, 1 test); 14 test patients are unlabeled.",
        color="#CBD5E1",
        fontsize=8.0,
        ha="center",
    )
    fig.savefig(FIG_DIR / "hero_longitudinal_pair.png", dpi=300, facecolor=BG_HEX, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)

    # 3. Full-Width Hook Banner: Ground Truth vs Phase A vs Phase B (~2850x1150 @ 300 DPI)
    fig = plt.figure(figsize=(9.5, 4.15), facecolor=BG_HEX)
    fig.suptitle(
        "Held-Out Result (training01, 0% Leakage): Phase A Frozen vs. Phase B Longitudinal SimCLR",
        color="white",
        fontsize=11.0,
        fontweight="bold",
        y=0.96,
    )
    fig.text(
        0.5,
        0.89,
        "No baseline mask given at input · BraTS SegResNet + SimCLR gains +5.0% overall Dice and +6.3% on New/Enlarging plaques",
        color="#94A3B8",
        fontsize=8.3,
        ha="center",
    )
    gs = fig.add_gridspec(1, 4, left=0.02, right=0.98, top=0.80, bottom=0.11, wspace=0.06)

    panels = [
        ("visit_t2_flair", "Follow-Up Visit 2 (FLAIR)", "#E2E8F0", False),
        ("gt_evolution", "Ground Truth Evolution", "#F8FAFC", True),
        ("phase_a_evol", "Phase A: Frozen BraTS\n(0.653 Dice | 0.361 New)", "#60A5FA", True),
        ("pred_evolution", "Phase B: + SimCLR Adapted\n(0.703 Dice | 0.424 New)", "#34D399", True),
    ]
    ew, eh = assets["gt_evolution"].size
    ezw0, ezw1 = int(ew * 0.45), int(ew * 0.87)
    ezh0, ezh1 = int(eh * 0.28), int(eh * 0.67)

    for col, (key, label, title_col, show_inset) in enumerate(panels):
        ax = fig.add_subplot(gs[0, col])
        ax.set_facecolor(BG_HEX)
        ax.imshow(assets[key])
        ax.set_title(label, color=title_col, fontsize=8.8, fontweight="bold", pad=6)
        border_col = "#10B981" if key == "pred_evolution" else "#1E293B"
        for sp in ax.spines.values():
            sp.set_edgecolor(border_col)
            sp.set_linewidth(1.8 if key == "pred_evolution" else 1.0)
        ax.set_xticks([])
        ax.set_yticks([])

        if show_inset:
            rect = patches.Rectangle((ezw0, ezh0), ezw1 - ezw0, ezh1 - ezh0, linewidth=1.0, edgecolor="#F59E0B", facecolor="none", linestyle="--")
            ax.add_patch(rect)
            # Crisp zoomed inset placed inside lower-right corner
            axins = ax.inset_axes([0.58, 0.02, 0.40, 0.36])
            axins.set_facecolor(BG_HEX)
            axins.imshow(assets[key].crop((ezw0, ezh0, ezw1, ezh1)))
            axins.set_xticks([])
            axins.set_yticks([])
            for sp in axins.spines.values():
                sp.set_edgecolor("#F59E0B")
                sp.set_linewidth(1.1)

    # Bottom clean 3-state legend bar
    legend_handles = [
        patches.Patch(color="#1E90FF", label="Stable Plaque (at t1 & t2)"),
        patches.Patch(color="#FF2E4C", label="New / Enlarging Plaque (Progression)"),
        patches.Patch(color="#00E676", label="Shrinking / Resolved Plaque"),
        patches.Patch(edgecolor="#F59E0B", facecolor="none", linestyle="--", label="2.5× Zoomed Lesion Rim"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=4,
        frameon=True,
        facecolor="#111827",
        edgecolor="#334155",
        labelcolor="white",
        fontsize=8.2,
        bbox_to_anchor=(0.5, 0.015),
    )
    fig.savefig(FIG_DIR / "hero_segmentation_comparison.png", dpi=300, facecolor=BG_HEX, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    print("[OK] Generated hero_modalities.png, hero_longitudinal_pair.png, hero_segmentation_comparison.png @ 300 DPI")


def compile_tikz_figure(tex_file: Path) -> None:
    """Compile a standalone .tex file to PDF via pdflatex, then render 300-DPI PNG."""
    stem = tex_file.stem
    out_pdf = FIG_DIR / f"{stem}.pdf"
    out_png_prefix = FIG_DIR / stem
    out_png = FIG_DIR / f"{stem}.png"

    with tempfile.TemporaryDirectory() as tmpdir:
        proc = subprocess.run(
            [
                "pdflatex",
                "-interaction=nonstopmode",
                "-halt-on-error",
                f"-output-directory={tmpdir}",
                tex_file.name,
            ],
            cwd=str(TIKZ_DIR),
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            print(proc.stdout[-2500:])
            print(proc.stderr[-1000:])
            raise RuntimeError(f"pdflatex failed on {tex_file.name}")

        built_pdf = Path(tmpdir) / f"{stem}.pdf"
        shutil.copy2(built_pdf, out_pdf)

    subprocess.run(
        ["pdftoppm", "-png", "-r", "300", "-singlefile", str(out_pdf), str(out_png_prefix)],
        check=True,
    )

    im = Image.open(out_png)
    print(f"[OK] Compiled {stem}: PDF + PNG ({im.size[0]}x{im.size[1]} @ 300 DPI)")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    assets = ensure_real_mri_assets()
    if {"flair", "mprage", "t2w", "pdw", "raters", "visit_t1_mask", "visit_t2_flair", "gt_evolution", "phase_a_evol", "pred_evolution"}.issubset(assets.keys()):
        generate_hero_figures(assets)

    tex_files = [
        TIKZ_DIR / "fig1_data_slicing_lopo.tex",
        TIKZ_DIR / "fig2_phase_b_simclr.tex",
        TIKZ_DIR / "fig3_siamese_unet_evolution.tex",
    ]
    for tex in tex_files:
        compile_tikz_figure(tex)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Compile standalone LaTeX/TikZ architecture figures into PDF, 300-DPI PNG, and SVG."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, Tuple

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = REPO_ROOT / "docs" / "figures"
TIKZ_DIR = FIG_DIR / "tikz"
ASSET_DIR = FIG_DIR / "assets"

SRC_MODALITY_IMG = Path(
    "/home/pras/.gemini/antigravity-cli/brain/a44668a4-fd19-445f-8c03-493924895413/scratch/nb_figs/01_cell6_img1.png"
)
SRC_EVOL_IMG = Path(
    "/home/pras/.gemini/antigravity-cli/brain/a44668a4-fd19-445f-8c03-493924895413/scratch/v2_results/v2_evolution_comparison.png"
)


def ensure_real_mri_assets() -> None:
    """Ensure cropped real ISBI 2015 MRI slices exist in docs/figures/assets/."""
    ASSET_DIR.mkdir(parents=True, exist_ok=True)

    modality_crops: Dict[str, Tuple[int, int, int, int]] = {
        "flair.png": (10, 71, 283, 386),
        "mprage.png": (367, 71, 640, 386),
        "t2w.png": (724, 71, 997, 386),
        "pdw.png": (1081, 71, 1354, 386),
    }
    if SRC_MODALITY_IMG.exists():
        im_mod = Image.open(SRC_MODALITY_IMG)
        for name, box in modality_crops.items():
            out_path = ASSET_DIR / name
            if not out_path.exists():
                im_mod.crop(box).save(out_path)

    evol_crops: Dict[str, Tuple[int, int, int, int]] = {
        "visit_t1_mask.png": (90, 119, 498, 607),
        "visit_t2_flair.png": (656, 119, 1064, 607),
        "gt_evolution.png": (1221, 119, 1629, 607),
        "pred_evolution.png": (2352, 119, 2760, 607),
    }
    if SRC_EVOL_IMG.exists():
        im_evol = Image.open(SRC_EVOL_IMG)
        for name, box in evol_crops.items():
            out_path = ASSET_DIR / name
            if not out_path.exists():
                im_evol.crop(box).save(out_path)

    patch_box = (180, 140, 340, 300)
    for src_name, dst_name in [
        ("visit_t1_mask.png", "patch_t1.png"),
        ("visit_t2_flair.png", "patch_t2.png"),
    ]:
        src_p = ASSET_DIR / src_name
        dst_p = ASSET_DIR / dst_name
        if src_p.exists() and not dst_p.exists():
            Image.open(src_p).crop(patch_box).save(dst_p)


def compile_tikz_figure(tex_file: Path) -> None:
    """Compile a standalone .tex file to PDF via pdflatex, then render 300-DPI PNG and SVG."""
    stem = tex_file.stem
    out_pdf = FIG_DIR / f"{stem}.pdf"
    out_png_prefix = FIG_DIR / stem
    out_png = FIG_DIR / f"{stem}.png"
    out_svg = FIG_DIR / f"{stem}.svg"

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

    # Render crisp 300-DPI PNG
    subprocess.run(
        ["pdftoppm", "-png", "-r", "300", "-singlefile", str(out_pdf), str(out_png_prefix)],
        check=True,
    )

    # Render standalone SVG via dvisvgm --pdf if available
    if shutil.which("dvisvgm"):
        subprocess.run(
            ["dvisvgm", "--pdf", "--no-fonts", "-v", "0", "-o", str(out_svg), str(out_pdf)],
            check=False,
        )

    im = Image.open(out_png)
    print(f"[OK] Compiled {stem}: PDF + PNG ({im.size[0]}x{im.size[1]} @ 300 DPI) + SVG")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    ensure_real_mri_assets()

    tex_files = [
        TIKZ_DIR / "fig1_data_slicing_lopo.tex",
        TIKZ_DIR / "fig2_phase_b_simclr.tex",
        TIKZ_DIR / "fig3_siamese_unet_evolution.tex",
    ]
    for tex in tex_files:
        compile_tikz_figure(tex)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Render a crisp PACS-style animated 3D axial Z-slice sweep GIF for README.md."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_NPZ = Path(
    "/home/pras/.gemini/antigravity-cli/brain/a44668a4-fd19-445f-8c03-493924895413/scratch/brats_results/training01_t01_to_t02_sweep.npz"
)
DEFAULT_OUT = REPO_ROOT / "docs" / "figures" / "hero_z_sweep.gif"

BG_HEX = "#0B0F19"
EVOL_CMAP = ListedColormap(["#1E90FF", "#FF2E4C", "#00E676"])


def _normalize_3d_foreground(vol: np.ndarray) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """Window 3D brain foreground globally to [0.06, 1.0] while keeping air at exact 0.0."""
    f = vol.astype(np.float32)
    fg = np.abs(f) > 1e-6
    disp = np.zeros_like(f, dtype=np.float32)
    if np.any(fg):
        lo, hi = np.percentile(f[fg], [1.0, 99.6])
        if hi > lo + 1e-6:
            scaled = np.clip((f - lo) / (hi - lo), 0.0, 1.0)
            disp[fg] = 0.06 + 0.94 * scaled[fg]
        else:
            disp[fg] = 0.5
        xs, ys, _ = np.where(fg)
        x0, x1 = max(0, int(xs.min()) - 8), min(f.shape[0], int(xs.max()) + 9)
        y0, y1 = max(0, int(ys.min()) - 8), min(f.shape[1], int(ys.max()) + 9)
    else:
        x0, x1, y0, y1 = 0, f.shape[0], 0, f.shape[1]
    return disp, (x0, x1, y0, y1)


def _evolution_state_map(m_t1: np.ndarray, m_t2: np.ndarray) -> np.ndarray:
    """Compute 3-state evolution label map: 1=Stable, 2=New/Enlarging, 3=Shrinking."""
    b1 = m_t1 > 0
    b2 = m_t2 > 0
    out = np.zeros(m_t2.shape, dtype=np.uint8)
    out[b1 & b2] = 1
    out[b2 & (~b1)] = 2
    out[b1 & (~b2)] = 3
    return out


def build_z_sweep_gif(
    npz_path: Path,
    out_gif: Path,
    z_min: int = 40,
    z_max: int = 128,
    z_step: int = 2,
    sample_dir: Path | None = None,
) -> None:
    """Render axial sweep frames with live Z-slider and mid-sagittal locator, then encode GIF."""
    data = np.load(npz_path)
    flair_t1_raw = data["flair_t1"]
    flair_t2_raw = data["flair_t2"]
    gt_t1 = data["gt_mask_t1"]
    gt_t2 = data["gt_mask_t2"]
    pred_a = data["pred_phase_a_t2"]
    pred_b = data["pred_phase_b_t2"]

    disp_t1, bbox1 = _normalize_3d_foreground(flair_t1_raw)
    disp_t2, bbox2 = _normalize_3d_foreground(flair_t2_raw)

    x0 = min(bbox1[0], bbox2[0])
    x1 = max(bbox1[1], bbox2[1])
    y0 = min(bbox1[2], bbox2[2])
    y1 = max(bbox1[3], bbox2[3])

    # Pre-crop axially rotated coordinates: rot90 maps axis0->col (x), axis1->row reversed (h - 1 - y)
    _, orig_h, depth = disp_t2.shape
    r0 = orig_h - y1
    r1 = orig_h - y0
    c0, c1 = x0, x1

    gt_evol = _evolution_state_map(gt_t1, gt_t2)
    pa_evol = _evolution_state_map(gt_t1, pred_a)
    pb_evol = _evolution_state_map(gt_t1, pred_b)

    # Peak lesion change slice (z=97 on training01_t01_to_t02)
    change_per_z = np.abs(gt_t2.astype(np.int16) - gt_t1.astype(np.int16)).sum(axis=(0, 1))
    peak_z = int(np.argmax(change_per_z))

    # Build monotonic Z sequence including peak_z explicitly
    z_values = list(range(z_min, z_max + 1, z_step))
    if peak_z not in z_values and z_min <= peak_z <= z_max:
        z_values.append(peak_z)
        z_values.sort()

    # Lesion area per slice (mm^2) across the sweep range for slider profile
    gt_area_all = gt_t2.sum(axis=(0, 1)).astype(np.float32) * 1.0
    pb_area_all = pred_b.sum(axis=(0, 1)).astype(np.float32) * 1.0
    zs_track = np.arange(z_min, z_max + 1)
    profile = gt_area_all[zs_track]
    profile_norm = profile / max(float(profile.max()), 1.0)

    # Mid-sagittal locator view (cropped tightly to brain y=[y0,y1], z=[6, 155])
    sag_raw = disp_t2[disp_t2.shape[0] // 2, :, :]
    sag_rot = np.rot90(sag_raw, k=1)  # rows: z descending (180..0), cols: y
    sz_top, sz_bot = depth - 156, depth - 6
    sag_crop = sag_rot[sz_top:sz_bot, y0:y1]

    plt.rcParams.update({"font.family": "DejaVu Sans"})

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        frame_idx = 0

        def _save_frame(img_rgb: Image.Image, repeat: int = 1) -> None:
            nonlocal frame_idx
            for _ in range(repeat):
                img_rgb.save(tmp_path / f"frame_{frame_idx:04d}.png")
                frame_idx += 1

        for zi, z in enumerate(z_values):
            fig = plt.figure(figsize=(8.4, 3.95), dpi=125, facecolor=BG_HEX)
            gs = fig.add_gridspec(
                2,
                4,
                height_ratios=[2.30, 0.96],
                left=0.02,
                right=0.98,
                top=0.775,
                bottom=0.05,
                wspace=0.06,
                hspace=0.20,
            )

            # Header bar
            fig.text(
                0.02,
                0.938,
                "3D Axial Slice Sweep — Held-Out Patient training01 (t1 → t2)",
                color="white",
                fontsize=11.0,
                fontweight="bold",
                va="center",
            )
            peak_note = "  ·  ★ Peak Evolution Slice" if z == peak_z else ""
            fig.text(
                0.02,
                0.875,
                f"GT Lesion Area: {gt_area_all[z] / 100.0:.2f} cm²  ·  Phase B SimCLR Pred: {pb_area_all[z] / 100.0:.2f} cm²{peak_note}",
                color="#10B981" if z == peak_z else "#94A3B8",
                fontsize=8.2,
                fontweight="bold" if z == peak_z else "normal",
                va="center",
            )

            badge_col = "#10B981" if z == peak_z else "#38BDF8"
            badge_lbl = f"Slice z = {z:03d} / {depth}"
            fig.text(
                0.98,
                0.922,
                badge_lbl,
                color=badge_col,
                fontsize=9.6,
                fontweight="bold",
                ha="right",
                va="center",
                bbox=dict(boxstyle="round,pad=0.32", facecolor="#111827", edgecolor=badge_col, linewidth=1.2),
            )

            panel_specs = [
                ("Visit 1 (FLAIR + Mask t1)", disp_t1, gt_t1, False, "#38BDF8"),
                ("Ground Truth Evolution", disp_t2, gt_evol, True, "#F8FAFC"),
                ("Phase A: Frozen BraTS", disp_t2, pa_evol, True, "#60A5FA"),
                ("Phase B: + SimCLR Adapted", disp_t2, pb_evol, True, "#34D399"),
            ]
            for col, (title, bg3d, ov3d, is_evol, tcol) in enumerate(panel_specs):
                ax = fig.add_subplot(gs[0, col])
                ax.set_facecolor(BG_HEX)
                sl = np.rot90(bg3d[:, :, z])[r0:r1, c0:c1]
                ax.imshow(sl, cmap="gray", vmin=0.0, vmax=1.0)
                ov = np.rot90(ov3d[:, :, z])[r0:r1, c0:c1]
                if is_evol:
                    masked = np.ma.masked_where(ov == 0, ov)
                    ax.imshow(masked, cmap=EVOL_CMAP, vmin=1, vmax=3, alpha=0.84, interpolation="nearest")
                else:
                    masked = np.ma.masked_where(ov < 0.5, ov)
                    ax.imshow(masked, cmap="cool", alpha=0.72, interpolation="nearest")
                ax.set_title(title, color=tcol, fontsize=8.8, fontweight="bold", pad=5)
                edge_col = "#10B981" if col == 3 else "#1E293B"
                lw = 1.6 if col == 3 else 0.9
                for sp in ax.spines.values():
                    sp.set_edgecolor(edge_col)
                    sp.set_linewidth(lw)
                ax.set_xticks([])
                ax.set_yticks([])

            # Bottom-left: Mid-Sagittal Brain Slice with moving horizontal Z line
            ax_sag = fig.add_subplot(gs[1, 0])
            ax_sag.set_facecolor(BG_HEX)
            ax_sag.imshow(sag_crop, cmap="gray", vmin=0.0, vmax=1.0, aspect="equal")
            z_row = (depth - 1 - z) - sz_top
            ax_sag.axhline(z_row, color="#F59E0B", linewidth=1.6, linestyle="-")
            ax_sag.set_title("Mid-Sagittal", color="#CBD5E1", fontsize=7.5, fontweight="bold", pad=3)
            for sp in ax_sag.spines.values():
                sp.set_edgecolor("#334155")
                sp.set_linewidth(0.9)
            ax_sag.set_xticks([])
            ax_sag.set_yticks([])

            # Bottom-right (spanning 3 cols): PACS-style Z-slider bar + Lesion Profile + Color Legend
            ax_sl = fig.add_subplot(gs[1, 1:])
            ax_sl.set_facecolor(BG_HEX)
            ax_sl.set_xlim(z_min - 2, z_max + 2)
            ax_sl.set_ylim(-1.15, 1.45)
            ax_sl.axis("off")

            # Subtle lesion-burden density silhouette above the slider rail
            ax_sl.fill_between(zs_track, 0.25, 0.25 + 0.70 * profile_norm, color="#1E293B", alpha=0.85)
            ax_sl.plot(zs_track, 0.25 + 0.70 * profile_norm, color="#475569", linewidth=1.0)

            # Base slider rail + active filled progress rail
            ax_sl.plot([z_min, z_max], [0.25, 0.25], color="#334155", linewidth=4.0, solid_capstyle="round")
            ax_sl.plot([z_min, z], [0.25, 0.25], color="#10B981", linewidth=4.0, solid_capstyle="round")

            # Peak slice tick mark
            ax_sl.plot([peak_z, peak_z], [0.05, 0.45], color="#F59E0B", linewidth=1.4, linestyle="--")
            ax_sl.text(peak_z, 1.05, f"Peak z={peak_z}", color="#F59E0B", fontsize=7.0, ha="center", va="bottom")

            # Interactive-style slider handle
            ax_sl.scatter([z], [0.25], s=95, color="#10B981", edgecolors="white", linewidths=1.5, zorder=5)
            ax_sl.text(z_min, -0.05, f"z={z_min} (Inferior)", color="#64748B", fontsize=7.2, ha="left", va="top")
            ax_sl.text(z_max, -0.05, f"z={z_max} (Superior)", color="#64748B", fontsize=7.2, ha="right", va="top")

            # 3-State Color Key directly underneath the slider
            legend_handles = [
                patches.Patch(color="#1E90FF", label="Stable Plaque"),
                patches.Patch(color="#FF2E4C", label="New / Enlarging"),
                patches.Patch(color="#00E676", label="Shrinking"),
            ]
            ax_sl.legend(
                handles=legend_handles,
                loc="lower center",
                ncol=3,
                frameon=True,
                facecolor="#111827",
                edgecolor="#334155",
                labelcolor="white",
                fontsize=7.6,
                bbox_to_anchor=(0.5, -0.06),
            )

            frame_png = tmp_path / "_render.png"
            fig.savefig(frame_png, dpi=125, facecolor=BG_HEX)
            plt.close(fig)

            pil_im = Image.open(frame_png).convert("RGB")
            if sample_dir is not None and z in (70, peak_z, 118):
                sample_dir.mkdir(parents=True, exist_ok=True)
                pil_im.save(sample_dir / f"sample_z{z:03d}.png")

            repeat = 12 if z == peak_z else (6 if zi == len(z_values) - 1 else 1)
            _save_frame(pil_im, repeat=repeat)

        out_gif.parent.mkdir(parents=True, exist_ok=True)
        palette = tmp_path / "palette.png"
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin is None:
            raise RuntimeError("ffmpeg is required to encode GIF cleanly.")

        subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-framerate",
                "10",
                "-i",
                str(tmp_path / "frame_%04d.png"),
                "-vf",
                "palettegen=max_colors=128:stats_mode=diff",
                str(palette),
            ],
            check=True,
            capture_output=True,
        )
        subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-framerate",
                "10",
                "-i",
                str(tmp_path / "frame_%04d.png"),
                "-i",
                str(palette),
                "-lavfi",
                "paletteuse=dither=bayer:bayer_scale=3:diff_mode=rectangle",
                "-loop",
                "0",
                str(out_gif),
            ],
            check=True,
            capture_output=True,
        )

    size_mb = out_gif.stat().st_size / (1024**2)
    im_check = Image.open(out_gif)
    n_frames = getattr(im_check, "n_frames", 1)
    print(f"[OK] Built {out_gif}: {im_check.size[0]}x{im_check.size[1]}, {n_frames} frames, {size_mb:.2f} MB")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build animated axial Z-slice sweep GIF.")
    parser.add_argument("--npz", type=Path, default=DEFAULT_NPZ)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--sample-dir", type=Path, default=None)
    args = parser.parse_args()
    build_z_sweep_gif(args.npz, args.out, sample_dir=args.sample_dir)


if __name__ == "__main__":
    main()

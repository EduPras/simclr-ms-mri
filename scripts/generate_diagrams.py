#!/usr/bin/env python3
"""Generate publication-grade SVG and 2x Retina PNG architecture diagrams with real ISBI 2015 MRI slices."""

from __future__ import annotations

import base64
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, Tuple

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = REPO_ROOT / "docs" / "figures"
ASSET_DIR = FIG_DIR / "assets"

SRC_MODALITY_IMG = Path(
    "/home/pras/.gemini/antigravity-cli/brain/a44668a4-fd19-445f-8c03-493924895413/scratch/nb_figs/01_cell6_img1.png"
)
SRC_EVOL_IMG = Path(
    "/home/pras/.gemini/antigravity-cli/brain/a44668a4-fd19-445f-8c03-493924895413/scratch/v2_results/v2_evolution_comparison.png"
)

FONT_SANS = 'Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif'
FONT_MONO = '"JetBrains Mono", "Fira Code", Menlo, Consolas, monospace'


def ensure_real_mri_assets() -> Dict[str, str]:
    """Crop clean real ISBI 2015 MRI slices into docs/figures/assets/ and return base64 data URIs."""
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

    # Zoomed periventricular lesion patch crops (for Figure 2 SimCLR)
    patch_box = (180, 140, 340, 300)
    for src_name, dst_name in [
        ("visit_t1_mask.png", "patch_t1.png"),
        ("visit_t2_flair.png", "patch_t2.png"),
    ]:
        src_p = ASSET_DIR / src_name
        dst_p = ASSET_DIR / dst_name
        if src_p.exists() and not dst_p.exists():
            Image.open(src_p).crop(patch_box).save(dst_p)

    uris: Dict[str, str] = {}
    for p in sorted(ASSET_DIR.glob("*.png")):
        b64 = base64.b64encode(p.read_bytes()).decode("ascii")
        uris[p.stem] = f"data:image/png;base64,{b64}"
    return uris


def svg_defs() -> str:
    """Shared SVG markers, gradients, and drop shadows."""
    return """
  <defs>
    <filter id="cardShadow" x="-4%" y="-4%" width="108%" height="110%">
      <feDropShadow dx="0" dy="3" stdDeviation="6" flood-color="#0F172A" flood-opacity="0.06"/>
    </filter>
    <filter id="softShadow" x="-8%" y="-8%" width="116%" height="120%">
      <feDropShadow dx="0" dy="2" stdDeviation="3.5" flood-color="#0F172A" flood-opacity="0.10"/>
    </filter>
    <marker id="arrowSlate" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#475569"/>
    </marker>
    <marker id="arrowBlue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#2563EB"/>
    </marker>
    <marker id="arrowTeal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#0D9488"/>
    </marker>
    <marker id="arrowAmber" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#D97706"/>
    </marker>
    <marker id="arrowRed" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#DC2626"/>
    </marker>
  </defs>
"""


def build_fig1_svg(assets: Dict[str, str]) -> str:
    """Figure 1: 4-Modality 3D MRI Preprocessing, Forward Pairing & Zero-Leakage LOPO Slicing."""
    w, h = 1600, 760

    # Cascading 3D stack coordinates (back-to-front: PD-w, T2-w, MPRAGE, FLAIR)
    stack_items = [
        ("pdw", "PD-w", "#7C3AED", 162, 162),
        ("t2w", "T2-w", "#0D9488", 128, 192),
        ("mprage", "MPRAGE (T1)", "#2563EB", 94, 222),
        ("flair", "FLAIR", "#DC2626", 60, 252),
    ]
    stack_svg = []
    for idx, (key, label, color, x, y) in enumerate(stack_items):
        clip_id = f"clip_{key}"
        stack_svg.append(
            f"""
    <clipPath id="{clip_id}"><rect x="{x}" y="{y}" width="204" height="216" rx="10"/></clipPath>
    <g filter="url(#softShadow)">
      <rect x="{x}" y="{y}" width="204" height="216" rx="10" fill="#1E293B" stroke="{color}" stroke-width="2.5"/>
      <image href="{assets[key]}" x="{x+2}" y="{y+2}" width="200" height="212" preserveAspectRatio="xMidYMid slice" clip-path="url(#{clip_id})"/>
      <rect x="{x+8}" y="{y+8}" width="{18 + len(label)*7.8}" height="22" rx="5" fill="{color}"/>
      <text x="{x+17}" y="{y+23}" font-family="{FONT_SANS}" font-size="11.5" font-weight="700" fill="#FFFFFF">{label}</text>
    </g>"""
        )

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">
  <rect width="{w}" height="{h}" fill="#FFFFFF"/>
  {svg_defs()}

  <!-- Header -->
  <text x="44" y="48" font-family="{FONT_SANS}" font-size="23" font-weight="800" fill="#0F172A">
    1. Multi-Sequence 3D MRI Preprocessing, Longitudinal Pairing &amp; Zero-Leakage LOPO Slicing
  </text>
  <text x="44" y="74" font-family="{FONT_SANS}" font-size="14" fill="#475569">
    ISBI 2015 Cohort: 19 Patients (5 Labeled + 14 Unlabeled) · 82 Co-Registered 3D Sessions (1 mm³ MNI Space) · 139 Forward Longitudinal Pairs
  </text>
  <line x1="44" y1="90" x2="1556" y2="90" stroke="#E2E8F0" stroke-width="1.5"/>

  <!-- ================= PANEL 1: 4-MODALITY 3D MRI STACK ================= -->
  <rect x="44" y="108" width="465" height="618" rx="14" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1.5" filter="url(#cardShadow)"/>
  <rect x="44" y="108" width="465" height="40" rx="14" fill="#334155"/>
  <rect x="44" y="134" width="465" height="14" fill="#334155"/>
  <text x="64" y="134" font-family="{FONT_SANS}" font-size="14.5" font-weight="700" fill="#FFFFFF">A. Co-Registered 4-Modality 3D Input</text>

  <!-- Isometric depth guideline -->
  <line x1="60" y1="252" x2="162" y2="162" stroke="#94A3B8" stroke-width="1.5" stroke-dasharray="4 4"/>
  <line x1="264" y1="468" x2="366" y2="378" stroke="#94A3B8" stroke-width="1.5" stroke-dasharray="4 4"/>
  {''.join(stack_svg)}

  <!-- Tensor shape & modality legend -->
  <rect x="386" y="166" width="106" height="190" rx="10" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.2"/>
  <text x="440" y="182" text-anchor="middle" font-family="{FONT_SANS}" font-size="11.5" font-weight="700" fill="#0F172A">4D Tensor</text>
  <text x="440" y="200" text-anchor="middle" font-family="{FONT_MONO}" font-size="10.5" font-weight="600" fill="#2563EB">[4, 181,</text>
  <text x="440" y="215" text-anchor="middle" font-family="{FONT_MONO}" font-size="10.5" font-weight="600" fill="#2563EB">217, 181]</text>
  <line x1="402" y1="227" x2="478" y2="227" stroke="#E2E8F0" stroke-width="1"/>
  <circle cx="406" cy="246" r="5" fill="#DC2626"/><text x="417" y="250" font-family="{FONT_SANS}" font-size="11" fill="#334155">FLAIR</text>
  <circle cx="406" cy="270" r="5" fill="#2563EB"/><text x="417" y="274" font-family="{FONT_SANS}" font-size="11" fill="#334155">MPRAGE</text>
  <circle cx="406" cy="294" r="5" fill="#0D9488"/><text x="417" y="298" font-family="{FONT_SANS}" font-size="11" fill="#334155">T2-w</text>
  <circle cx="406" cy="318" r="5" fill="#7C3AED"/><text x="417" y="322" font-family="{FONT_SANS}" font-size="11" fill="#334155">PD-w</text>

  <!-- Foreground Z-Score Normalization Box -->
  <rect x="64" y="495" width="425" height="210" rx="12" fill="#FFFFFF" stroke="#2563EB" stroke-width="1.5"/>
  <rect x="64" y="495" width="425" height="32" rx="12" fill="#EFF6FF"/>
  <rect x="64" y="515" width="425" height="12" fill="#EFF6FF"/>
  <text x="80" y="516" font-family="{FONT_SANS}" font-size="13" font-weight="700" fill="#1E3A8A">Foreground Z-Score Normalization (Per Visit &amp; Modality)</text>

  <rect x="82" y="540" width="389" height="48" rx="8" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1"/>
  <text x="276" y="569" text-anchor="middle" font-family="{FONT_MONO}" font-size="13.5" font-weight="700" fill="#0F172A">
    Ĩ_c(v) = (I_c(v) − μ_{'{c,Ω}'}) / σ_{'{c,Ω}'}   for v ∈ Ω
  </text>

  <text x="82" y="612" font-family="{FONT_SANS}" font-size="12" fill="#334155">• Brain parenchyma mask Ω = &#123;v : ∃c, |I_c(v)| &gt; 0&#125;; background air stays 0.</text>
  <text x="82" y="635" font-family="{FONT_SANS}" font-size="12" fill="#334155">• Aligns scanner intensity drift across visits t₁ → t₂ so healthy</text>
  <text x="92" y="653" font-family="{FONT_SANS}" font-size="12" fill="#334155">white matter cancels near 0.0 while bright MS plaques stay ~+3σ.</text>
  <rect x="82" y="667" width="389" height="26" rx="6" fill="#EFF6FF"/>
  <text x="276" y="684" text-anchor="middle" font-family="{FONT_SANS}" font-size="11.5" font-weight="600" fill="#1E40AF">
    Cached in RAM via InMemoryVolumeCache (82 scans ≈ 9.2 GB)
  </text>

  <!-- Arrow Panel 1 -> Panel 2 -->
  <line x1="509" y1="400" x2="544" y2="400" stroke="#475569" stroke-width="2.5" marker-end="url(#arrowSlate)"/>

  <!-- ================= PANEL 2: COMBINATORIAL PAIRING & LOPO SPLIT ================= -->
  <rect x="550" y="108" width="490" height="618" rx="14" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1.5" filter="url(#cardShadow)"/>
  <rect x="550" y="108" width="490" height="40" rx="14" fill="#0D9488"/>
  <rect x="550" y="134" width="490" height="14" fill="#0D9488"/>
  <text x="570" y="134" font-family="{FONT_SANS}" font-size="14.5" font-weight="700" fill="#FFFFFF">B. Longitudinal Pairing &amp; Zero-Leakage 5-Fold LOPO</text>

  <!-- Combinatorial Visit Timeline Box -->
  <rect x="570" y="164" width="450" height="236" rx="12" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.2"/>
  <text x="588" y="188" font-family="{FONT_SANS}" font-size="13" font-weight="700" fill="#0F172A">Ordered Forward Pairs (tᵢ, tⱼ) with tᵢ &lt; tⱼ  [N = C(T, 2)]</text>

  <!-- Timeline baseline & nodes -->
  <line x1="635" y1="305" x2="955" y2="305" stroke="#94A3B8" stroke-width="2"/>
  <!-- Curved arcs for all 6 pairs -->
  <path d="M 635 287 Q 688 250 741 287" fill="none" stroke="#0D9488" stroke-width="2" marker-end="url(#arrowTeal)"/>
  <path d="M 741 287 Q 795 250 849 287" fill="none" stroke="#0D9488" stroke-width="2" marker-end="url(#arrowTeal)"/>
  <path d="M 849 287 Q 902 250 955 287" fill="none" stroke="#0D9488" stroke-width="2" marker-end="url(#arrowTeal)"/>

  <path d="M 635 285 Q 742 215 849 285" fill="none" stroke="#2563EB" stroke-width="2" stroke-dasharray="5 3" marker-end="url(#arrowBlue)"/>
  <path d="M 741 285 Q 848 215 955 285" fill="none" stroke="#2563EB" stroke-width="2" stroke-dasharray="5 3" marker-end="url(#arrowBlue)"/>

  <path d="M 635 283 Q 795 182 955 283" fill="none" stroke="#D97706" stroke-width="2.2" marker-end="url(#arrowAmber)"/>

  <!-- Arc labels -->
  <rect x="760" y="198" width="70" height="20" rx="5" fill="#FFFBEB" stroke="#D97706" stroke-width="1"/>
  <text x="795" y="212" text-anchor="middle" font-family="{FONT_SANS}" font-size="10.5" font-weight="700" fill="#92400E">Δt = 3</text>
  <rect x="812" y="226" width="56" height="18" rx="4" fill="#EFF6FF"/>
  <text x="840" y="239" text-anchor="middle" font-family="{FONT_SANS}" font-size="10" font-weight="700" fill="#1E40AF">Δt = 2</text>
  <rect x="665" y="246" width="46" height="17" rx="4" fill="#F0FDFA" stroke="#5EEAD4" stroke-width="0.8"/>
  <text x="688" y="258" text-anchor="middle" font-family="{FONT_SANS}" font-size="9.8" font-weight="700" fill="#0F766E">Δt = 1</text>

  <!-- Visit circles -->
  <circle cx="635" cy="305" r="18" fill="#0F172A"/><text x="635" y="310" text-anchor="middle" font-family="{FONT_SANS}" font-size="12.5" font-weight="700" fill="#FFFFFF">t₁</text>
  <circle cx="741" cy="305" r="18" fill="#0F172A"/><text x="741" y="310" text-anchor="middle" font-family="{FONT_SANS}" font-size="12.5" font-weight="700" fill="#FFFFFF">t₂</text>
  <circle cx="849" cy="305" r="18" fill="#0F172A"/><text x="849" y="310" text-anchor="middle" font-family="{FONT_SANS}" font-size="12.5" font-weight="700" fill="#FFFFFF">t₃</text>
  <circle cx="955" cy="305" r="18" fill="#0F172A"/><text x="955" y="310" text-anchor="middle" font-family="{FONT_SANS}" font-size="12.5" font-weight="700" fill="#FFFFFF">t₄</text>

  <rect x="588" y="340" width="414" height="46" rx="8" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1"/>
  <text x="795" y="359" text-anchor="middle" font-family="{FONT_SANS}" font-size="11.5" font-weight="600" fill="#0F172A">
    Example: 4 visits → 6 pairs · 5 visits → 10 pairs · Total = 139 Pairs
  </text>
  <text x="795" y="376" text-anchor="middle" font-family="{FONT_MONO}" font-size="11" fill="#D97706">
    Normalized time gap: Δt_norm = (t_j − t_i) / 4.0  ∈ &#123;0.25, 0.50, 0.75, 1.00&#125;
  </text>

  <!-- Zero-Leakage 5-Fold LOPO Split Box -->
  <rect x="570" y="416" width="450" height="292" rx="12" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.2"/>
  <text x="588" y="440" font-family="{FONT_SANS}" font-size="13" font-weight="700" fill="#0F172A">Strict Patient-Level LOPO Split (Fold 0 Shown)</text>

  <!-- Pool 1: SimCLR -->
  <rect x="588" y="454" width="414" height="72" rx="9" fill="#F0FDFA" stroke="#0D9488" stroke-width="1.5"/>
  <text x="604" y="476" font-family="{FONT_SANS}" font-size="12.5" font-weight="700" fill="#134E4A">Phase B SimCLR Pool (Unlabeled SSL)</text>
  <text x="604" y="496" font-family="{FONT_SANS}" font-size="11.5" fill="#0F766E">14 Unlabeled (test01–14) + 4 Train (training02–05)</text>
  <text x="604" y="514" font-family="{FONT_MONO}" font-size="11" font-weight="700" fill="#0D9488">= 18 Patients · 133 Visit Pairs · NO Lesion Masks</text>

  <!-- Pool 2: Supervised Seg Train -->
  <rect x="588" y="538" width="414" height="68" rx="9" fill="#EFF6FF" stroke="#2563EB" stroke-width="1.5"/>
  <text x="604" y="560" font-family="{FONT_SANS}" font-size="12.5" font-weight="700" fill="#1E3A8A">Downstream Supervised Train Pool</text>
  <text x="604" y="580" font-family="{FONT_SANS}" font-size="11.5" fill="#1D4ED8">4 Labeled Patients (training02–05) with Dual Raters</text>
  <text x="604" y="597" font-family="{FONT_MONO}" font-size="11" font-weight="700" fill="#2563EB">= 28 Labeled Visit Pairs (Mask1 Target)</text>

  <!-- Pool 3: Held-Out Val -->
  <rect x="588" y="618" width="414" height="76" rx="9" fill="#FEF2F2" stroke="#DC2626" stroke-width="1.6"/>
  <text x="604" y="640" font-family="{FONT_SANS}" font-size="12.5" font-weight="700" fill="#7F1D1D">Strict Held-Out Validation Patient</text>
  <text x="604" y="660" font-family="{FONT_SANS}" font-size="11.5" fill="#991B1B">1 Patient (training01 · 6 Pairs) — 0% Exposure in SimCLR or Seg</text>
  <text x="604" y="679" font-family="{FONT_SANS}" font-size="11" font-weight="700" fill="#DC2626">Human Expert Inter-Rater Ceiling (Mask1 vs Mask2) = 0.7342 Dice</text>

  <!-- Arrow Panel 2 -> Panel 3 -->
  <line x1="1040" y1="400" x2="1075" y2="400" stroke="#475569" stroke-width="2.5" marker-end="url(#arrowSlate)"/>

  <!-- ================= PANEL 3: ALIGNED 64^3 3D PATCH SLICING ================= -->
  <rect x="1081" y="108" width="475" height="618" rx="14" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1.5" filter="url(#cardShadow)"/>
  <rect x="1081" y="108" width="475" height="40" rx="14" fill="#D97706"/>
  <rect x="1081" y="134" width="475" height="14" fill="#D97706"/>
  <text x="1101" y="134" font-family="{FONT_SANS}" font-size="14.5" font-weight="700" fill="#FFFFFF">C. Aligned 64×64×64 3D Patch Slicing</text>

  <!-- Visit t1 + 3D Patch Box -->
  <clipPath id="clip_v1_s"><rect x="1103" y="168" width="198" height="236" rx="10"/></clipPath>
  <rect x="1103" y="168" width="198" height="236" rx="10" fill="#0F172A" stroke="#334155" stroke-width="1.8"/>
  <image href="{assets['visit_t1_mask']}" x="1103" y="168" width="198" height="236" preserveAspectRatio="xMidYMid slice" clip-path="url(#clip_v1_s)"/>
  <rect x="1112" y="176" width="122" height="22" rx="5" fill="#0F172A" fill-opacity="0.85"/>
  <text x="1120" y="191" font-family="{FONT_SANS}" font-size="11" font-weight="700" fill="#FFFFFF">Visit t₁ (+ Mask₁)</text>
  <!-- 3D wireframe cube overlay at periventricular center -->
  <rect x="1192" y="232" width="68" height="68" fill="#F59E0B" fill-opacity="0.16" stroke="#F59E0B" stroke-width="2.2"/>
  <rect x="1204" y="220" width="68" height="68" fill="none" stroke="#FBBF24" stroke-width="1.5" stroke-dasharray="4 3"/>
  <line x1="1192" y1="232" x2="1204" y2="220" stroke="#FBBF24" stroke-width="1.5"/>
  <line x1="1260" y1="232" x2="1272" y2="220" stroke="#FBBF24" stroke-width="1.5"/>
  <line x1="1192" y1="300" x2="1204" y2="288" stroke="#FBBF24" stroke-width="1.5"/>
  <line x1="1260" y1="300" x2="1272" y2="288" stroke="#FBBF24" stroke-width="1.5"/>

  <!-- Visit t2 + 3D Patch Box -->
  <clipPath id="clip_v2_s"><rect x="1335" y="168" width="198" height="236" rx="10"/></clipPath>
  <rect x="1335" y="168" width="198" height="236" rx="10" fill="#0F172A" stroke="#334155" stroke-width="1.8"/>
  <image href="{assets['visit_t2_flair']}" x="1335" y="168" width="198" height="236" preserveAspectRatio="xMidYMid slice" clip-path="url(#clip_v2_s)"/>
  <rect x="1344" y="176" width="102" height="22" rx="5" fill="#0F172A" fill-opacity="0.85"/>
  <text x="1352" y="191" font-family="{FONT_SANS}" font-size="11" font-weight="700" fill="#FFFFFF">Visit t₂ FLAIR</text>
  <!-- 3D wireframe cube overlay -->
  <rect x="1424" y="232" width="68" height="68" fill="#F59E0B" fill-opacity="0.16" stroke="#F59E0B" stroke-width="2.2"/>
  <rect x="1436" y="220" width="68" height="68" fill="none" stroke="#FBBF24" stroke-width="1.5" stroke-dasharray="4 3"/>
  <line x1="1424" y1="232" x2="1436" y2="220" stroke="#FBBF24" stroke-width="1.5"/>
  <line x1="1492" y1="232" x2="1504" y2="220" stroke="#FBBF24" stroke-width="1.5"/>
  <line x1="1424" y1="300" x2="1436" y2="288" stroke="#FBBF24" stroke-width="1.5"/>
  <line x1="1492" y1="300" x2="1504" y2="288" stroke="#FBBF24" stroke-width="1.5"/>

  <!-- Shared coordinate sync badge -->
  <rect x="1138" y="416" width="360" height="32" rx="8" fill="#FFFBEB" stroke="#D97706" stroke-width="1.3"/>
  <text x="1318" y="436" text-anchor="middle" font-family="{FONT_SANS}" font-size="11.8" font-weight="700" fill="#92400E">
    Cropped at Same MNI Center (x, y, z) → Tensor [4, 64, 64, 64]
  </text>

  <!-- Branch arrows down to two samplers -->
  <path d="M 1245 448 L 1245 470 L 1205 470 L 1205 492" fill="none" stroke="#0D9488" stroke-width="2" marker-end="url(#arrowTeal)"/>
  <path d="M 1390 448 L 1390 470 L 1430 470 L 1430 492" fill="none" stroke="#2563EB" stroke-width="2" marker-end="url(#arrowBlue)"/>

  <!-- Sampler 1: SimCLR -->
  <rect x="1101" y="500" width="212" height="206" rx="11" fill="#FFFFFF" stroke="#0D9488" stroke-width="1.6"/>
  <rect x="1101" y="500" width="212" height="32" rx="11" fill="#F0FDFA"/>
  <rect x="1101" y="520" width="212" height="12" fill="#F0FDFA"/>
  <text x="1207" y="521" text-anchor="middle" font-family="{FONT_SANS}" font-size="12" font-weight="700" fill="#134E4A">SimCLR Patch Sampler</text>
  <text x="1115" y="553" font-family="{FONT_SANS}" font-size="11.5" font-weight="600" fill="#0F172A">16 pairs / visit-pair / epoch</text>
  <text x="1115" y="576" font-family="{FONT_SANS}" font-size="11" fill="#334155">• 4 canonical white-matter</text>
  <text x="1123" y="592" font-family="{FONT_SANS}" font-size="11" fill="#334155">anchor zones (75% prob)</text>
  <text x="1115" y="614" font-family="{FONT_SANS}" font-size="11" fill="#334155">• ±6 mm spatial jitter</text>
  <text x="1115" y="636" font-family="{FONT_SANS}" font-size="11" fill="#334155">• Independent 3D Cutout,</text>
  <text x="1123" y="652" font-family="{FONT_SANS}" font-size="11" fill="#334155">Gamma &amp; Gaussian noise</text>
  <rect x="1115" y="666" width="184" height="26" rx="6" fill="#F0FDFA"/>
  <text x="1207" y="683" text-anchor="middle" font-family="{FONT_MONO}" font-size="10.5" font-weight="700" fill="#0D9488">2,128 3D patch pairs / ep</text>

  <!-- Sampler 2: Supervised Seg -->
  <rect x="1325" y="500" width="212" height="206" rx="11" fill="#FFFFFF" stroke="#2563EB" stroke-width="1.6"/>
  <rect x="1325" y="500" width="212" height="32" rx="11" fill="#EFF6FF"/>
  <rect x="1325" y="520" width="212" height="12" fill="#EFF6FF"/>
  <text x="1431" y="521" text-anchor="middle" font-family="{FONT_SANS}" font-size="12" font-weight="700" fill="#1E3A8A">Seg Patch Sampler</text>
  <text x="1339" y="553" font-family="{FONT_SANS}" font-size="11.5" font-weight="600" fill="#0F172A">16 pairs / visit-pair / epoch</text>
  <text x="1339" y="576" font-family="{FONT_SANS}" font-size="11" fill="#334155">• 75% centered on M_t2</text>
  <text x="1347" y="592" font-family="{FONT_SANS}" font-size="11" fill="#334155">lesions (pos:neg = 3:1)</text>
  <text x="1339" y="614" font-family="{FONT_SANS}" font-size="11" fill="#334155">• 25% healthy brain fg</text>
  <text x="1339" y="636" font-family="{FONT_SANS}" font-size="11" fill="#334155">• Sync 3D Rot90 &amp; Flips</text>
  <text x="1347" y="652" font-family="{FONT_SANS}" font-size="11" fill="#334155">(0-voxel padding at edges)</text>
  <rect x="1339" y="666" width="184" height="26" rx="6" fill="#EFF6FF"/>
  <text x="1431" y="683" text-anchor="middle" font-family="{FONT_MONO}" font-size="10.5" font-weight="700" fill="#2563EB">448 3D patch pairs / ep</text>
</svg>"""


def build_fig2_svg(assets: Dict[str, str]) -> str:
    """Figure 2: Phase B Hybrid Longitudinal SimCLR + Auxiliary Δt Pretraining."""
    w, h = 1600, 720
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">
  <rect width="{w}" height="{h}" fill="#FFFFFF"/>
  {svg_defs()}

  <!-- Header -->
  <text x="44" y="48" font-family="{FONT_SANS}" font-size="23" font-weight="800" fill="#0F172A">
    2. Phase B: Hybrid Longitudinal SimCLR + Auxiliary Δt Domain Adaptation
  </text>
  <text x="44" y="74" font-family="{FONT_SANS}" font-size="14" fill="#475569">
    Self-Supervised Pretraining Across 18 Patients (133 Visit Pairs, Zero Lesion Masks) · Defeating Coordinate Shortcuts &amp; Lesion Collapse
  </text>
  <line x1="44" y1="90" x2="1556" y2="90" stroke="#E2E8F0" stroke-width="1.5"/>

  <!-- ================= COLUMN 1: ALIGNED AUGMENTED 64^3 PATCHES ================= -->
  <rect x="44" y="112" width="320" height="572" rx="14" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1.5" filter="url(#cardShadow)"/>
  <rect x="44" y="112" width="320" height="38" rx="14" fill="#334155"/>
  <rect x="44" y="136" width="320" height="14" fill="#334155"/>
  <text x="62" y="136" font-family="{FONT_SANS}" font-size="14" font-weight="700" fill="#FFFFFF">1. Augmented 64³ Patch Pair</text>

  <!-- Patch t1 with 3D Cutout blocks -->
  <clipPath id="clip_pt1"><rect x="104" y="168" width="200" height="175" rx="10"/></clipPath>
  <rect x="104" y="168" width="200" height="175" rx="10" fill="#0F172A" stroke="#0D9488" stroke-width="2"/>
  <image href="{assets['patch_t1']}" x="104" y="168" width="200" height="175" preserveAspectRatio="xMidYMid slice" clip-path="url(#clip_pt1)"/>
  <!-- Visual 3D Cutout masks -->
  <rect x="128" y="218" width="34" height="34" rx="3" fill="#0F172A" fill-opacity="0.88" stroke="#F8FAFC" stroke-width="1" stroke-dasharray="3 2"/>
  <rect x="236" y="274" width="40" height="30" rx="3" fill="#0F172A" fill-opacity="0.88" stroke="#F8FAFC" stroke-width="1" stroke-dasharray="3 2"/>
  <rect x="112" y="176" width="128" height="22" rx="5" fill="#0F172A" fill-opacity="0.85"/>
  <text x="120" y="191" font-family="{FONT_SANS}" font-size="11" font-weight="700" fill="#FFFFFF">p_t1 [4, 64, 64, 64]</text>

  <!-- Patch t2 with independent 3D Cutout blocks -->
  <clipPath id="clip_pt2"><rect x="104" y="366" width="200" height="175" rx="10"/></clipPath>
  <rect x="104" y="366" width="200" height="175" rx="10" fill="#0F172A" stroke="#0D9488" stroke-width="2"/>
  <image href="{assets['patch_t2']}" x="104" y="366" width="200" height="175" preserveAspectRatio="xMidYMid slice" clip-path="url(#clip_pt2)"/>
  <rect x="214" y="405" width="38" height="38" rx="3" fill="#0F172A" fill-opacity="0.88" stroke="#F8FAFC" stroke-width="1" stroke-dasharray="3 2"/>
  <rect x="134" y="482" width="34" height="34" rx="3" fill="#0F172A" fill-opacity="0.88" stroke="#F8FAFC" stroke-width="1" stroke-dasharray="3 2"/>
  <rect x="112" y="374" width="128" height="22" rx="5" fill="#0F172A" fill-opacity="0.85"/>
  <text x="120" y="389" font-family="{FONT_SANS}" font-size="11" font-weight="700" fill="#FFFFFF">p_t2 [4, 64, 64, 64]</text>

  <!-- Anti-shortcut badges -->
  <rect x="64" y="558" width="280" height="50" rx="8" fill="#FFFFFF" stroke="#0D9488" stroke-width="1.3"/>
  <text x="204" y="578" text-anchor="middle" font-family="{FONT_SANS}" font-size="11.5" font-weight="700" fill="#134E4A">3D Cutout + Gamma + Rot90 + Noise</text>
  <text x="204" y="596" text-anchor="middle" font-family="{FONT_SANS}" font-size="10.8" fill="#475569">Breaks raw template &amp; gain shortcuts</text>

  <rect x="64" y="618" width="280" height="48" rx="8" fill="#FFFBEB" stroke="#D97706" stroke-width="1.3"/>
  <text x="204" y="638" text-anchor="middle" font-family="{FONT_SANS}" font-size="11.5" font-weight="700" fill="#92400E">Canonical Anchor Hard Negatives</text>
  <text x="204" y="655" text-anchor="middle" font-family="{FONT_SANS}" font-size="10.8" fill="#78350F">Same MNI region across different patients</text>

  <!-- Arrows Col 1 -> Col 2 -->
  <line x1="364" y1="255" x2="424" y2="255" stroke="#0D9488" stroke-width="2.5" marker-end="url(#arrowTeal)"/>
  <line x1="364" y1="454" x2="424" y2="454" stroke="#0D9488" stroke-width="2.5" marker-end="url(#arrowTeal)"/>

  <!-- ================= COLUMN 2: SHARED ENCODER (SELECTIVE UNFREEZING) ================= -->
  <rect x="430" y="112" width="440" height="572" rx="14" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1.5" filter="url(#cardShadow)"/>
  <rect x="430" y="112" width="440" height="38" rx="14" fill="#1E293B"/>
  <rect x="430" y="136" width="440" height="14" fill="#1E293B"/>
  <text x="448" y="136" font-family="{FONT_SANS}" font-size="14" font-weight="700" fill="#FFFFFF">2. Shared 3D Encoder (Selective Unfreezing)</text>

  <!-- Upper Encoder Stream (p_t1) -->
  <rect x="450" y="182" width="150" height="145" rx="10" fill="#EFF6FF" stroke="#2563EB" stroke-width="2"/>
  <text x="525" y="206" text-anchor="middle" font-family="{FONT_SANS}" font-size="12.5" font-weight="700" fill="#1E3A8A">FROZEN Early</text>
  <text x="525" y="226" text-anchor="middle" font-family="{FONT_MONO}" font-size="10.5" fill="#1D4ED8">ResNet: conv1–L2</text>
  <text x="525" y="244" text-anchor="middle" font-family="{FONT_MONO}" font-size="10.5" fill="#1D4ED8">BraTS: down[0..1]</text>
  <rect x="466" y="260" width="118" height="48" rx="6" fill="#DBEAFE"/>
  <text x="525" y="280" text-anchor="middle" font-family="{FONT_SANS}" font-size="10.5" font-weight="700" fill="#1E40AF">Preserves fine</text>
  <text x="525" y="296" text-anchor="middle" font-family="{FONT_SANS}" font-size="10.5" font-weight="700" fill="#1E40AF">edge &amp; BN stats</text>

  <line x1="600" y1="255" x2="626" y2="255" stroke="#475569" stroke-width="2" marker-end="url(#arrowSlate)"/>

  <rect x="632" y="182" width="146" height="145" rx="10" fill="#F0FDFA" stroke="#0D9488" stroke-width="2"/>
  <text x="705" y="206" text-anchor="middle" font-family="{FONT_SANS}" font-size="12.5" font-weight="700" fill="#134E4A">UNFROZEN Deep</text>
  <text x="705" y="226" text-anchor="middle" font-family="{FONT_MONO}" font-size="10.5" fill="#0F766E">ResNet: L3 + L4</text>
  <text x="705" y="244" text-anchor="middle" font-family="{FONT_MONO}" font-size="10.5" fill="#0F766E">BraTS: down[2..3]</text>
  <rect x="646" y="260" width="118" height="48" rx="6" fill="#CCFBF1"/>
  <text x="705" y="280" text-anchor="middle" font-family="{FONT_SANS}" font-size="10.5" font-weight="700" fill="#115E59">Adapts semantics</text>
  <text x="705" y="296" text-anchor="middle" font-family="{FONT_SANS}" font-size="10.5" font-weight="700" fill="#115E59">to MS pathology</text>

  <line x1="778" y1="255" x2="796" y2="255" stroke="#0D9488" stroke-width="2" marker-end="url(#arrowTeal)"/>
  <rect x="800" y="206" width="54" height="98" rx="8" fill="#FFFFFF" stroke="#0D9488" stroke-width="1.8"/>
  <text x="827" y="244" text-anchor="middle" font-family="{FONT_SANS}" font-size="11.5" font-weight="700" fill="#0F172A">GAP</text>
  <text x="827" y="260" text-anchor="middle" font-family="{FONT_SANS}" font-size="10.5" fill="#475569">3D</text>
  <text x="827" y="285" text-anchor="middle" font-family="{FONT_MONO}" font-size="11.5" font-weight="700" fill="#0D9488">z_t1</text>

  <!-- Shared Weights Connector -->
  <line x1="525" y1="327" x2="525" y2="381" stroke="#64748B" stroke-width="2" stroke-dasharray="4 3"/>
  <line x1="705" y1="327" x2="705" y2="381" stroke="#64748B" stroke-width="2" stroke-dasharray="4 3"/>
  <rect x="545" y="340" width="140" height="28" rx="14" fill="#FFFFFF" stroke="#475569" stroke-width="1.5"/>
  <text x="615" y="358" text-anchor="middle" font-family="{FONT_SANS}" font-size="11.5" font-weight="700" fill="#0F172A">Shared Weights θ</text>

  <!-- Lower Encoder Stream (p_t2) -->
  <rect x="450" y="381" width="150" height="145" rx="10" fill="#EFF6FF" stroke="#2563EB" stroke-width="2"/>
  <text x="525" y="405" text-anchor="middle" font-family="{FONT_SANS}" font-size="12.5" font-weight="700" fill="#1E3A8A">FROZEN Early</text>
  <text x="525" y="425" text-anchor="middle" font-family="{FONT_MONO}" font-size="10.5" fill="#1D4ED8">ResNet: conv1–L2</text>
  <text x="525" y="443" text-anchor="middle" font-family="{FONT_MONO}" font-size="10.5" fill="#1D4ED8">BraTS: down[0..1]</text>
  <rect x="466" y="459" width="118" height="48" rx="6" fill="#DBEAFE"/>
  <text x="525" y="479" text-anchor="middle" font-family="{FONT_SANS}" font-size="10.5" font-weight="700" fill="#1E40AF">Preserves fine</text>
  <text x="525" y="495" text-anchor="middle" font-family="{FONT_SANS}" font-size="10.5" font-weight="700" fill="#1E40AF">edge &amp; BN stats</text>

  <line x1="600" y1="454" x2="626" y2="454" stroke="#475569" stroke-width="2" marker-end="url(#arrowSlate)"/>

  <rect x="632" y="381" width="146" height="145" rx="10" fill="#F0FDFA" stroke="#0D9488" stroke-width="2"/>
  <text x="705" y="405" text-anchor="middle" font-family="{FONT_SANS}" font-size="12.5" font-weight="700" fill="#134E4A">UNFROZEN Deep</text>
  <text x="705" y="425" text-anchor="middle" font-family="{FONT_MONO}" font-size="10.5" fill="#0F766E">ResNet: L3 + L4</text>
  <text x="705" y="443" text-anchor="middle" font-family="{FONT_MONO}" font-size="10.5" fill="#0F766E">BraTS: down[2..3]</text>
  <rect x="646" y="459" width="118" height="48" rx="6" fill="#CCFBF1"/>
  <text x="705" y="479" text-anchor="middle" font-family="{FONT_SANS}" font-size="10.5" font-weight="700" fill="#115E59">Adapts semantics</text>
  <text x="705" y="495" text-anchor="middle" font-family="{FONT_SANS}" font-size="10.5" font-weight="700" fill="#115E59">to MS pathology</text>

  <line x1="778" y1="454" x2="796" y2="454" stroke="#0D9488" stroke-width="2" marker-end="url(#arrowTeal)"/>
  <rect x="800" y="405" width="54" height="98" rx="8" fill="#FFFFFF" stroke="#0D9488" stroke-width="1.8"/>
  <text x="827" y="443" text-anchor="middle" font-family="{FONT_SANS}" font-size="11.5" font-weight="700" fill="#0F172A">GAP</text>
  <text x="827" y="459" text-anchor="middle" font-family="{FONT_SANS}" font-size="10.5" fill="#475569">3D</text>
  <text x="827" y="484" text-anchor="middle" font-family="{FONT_MONO}" font-size="11.5" font-weight="700" fill="#0D9488">z_t2</text>

  <!-- Latent Embedding Spec Pill -->
  <rect x="450" y="552" width="400" height="112" rx="10" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.2"/>
  <text x="650" y="577" text-anchor="middle" font-family="{FONT_SANS}" font-size="12.5" font-weight="700" fill="#0F172A">Latent Embedding Vector z_t ∈ ℝᵈ</text>
  <text x="650" y="600" text-anchor="middle" font-family="{FONT_MONO}" font-size="11.5" fill="#2563EB">MedicalNet ResNet-18: d = 512 (30.97M / 33.05M unfrozen)</text>
  <text x="650" y="620" text-anchor="middle" font-family="{FONT_MONO}" font-size="11.5" fill="#0D9488">BraTS SegResNet:     d = 128 (4.2M / 4.7M lightweight)</text>
  <text x="650" y="644" text-anchor="middle" font-family="{FONT_SANS}" font-size="11" fill="#475569">AdamW (lr = 5e-5, CosineAnnealing, BF16 AMP, 40 Epochs)</text>

  <!-- Arrows Col 2 -> Col 3 -->
  <path d="M 854 240 L 920 240" fill="none" stroke="#0D9488" stroke-width="2.4" marker-end="url(#arrowTeal)"/>
  <path d="M 854 426 L 892 426 L 892 282 L 920 282" fill="none" stroke="#0D9488" stroke-width="2.4" marker-end="url(#arrowTeal)"/>
  <path d="M 854 272 L 906 272 L 906 530 L 920 530" fill="none" stroke="#D97706" stroke-width="2.4" marker-end="url(#arrowAmber)"/>
  <path d="M 854 468 L 920 468 L 920 558" fill="none" stroke="#D97706" stroke-width="2.4"/>

  <!-- ================= COLUMN 3: DUAL ANTI-COLLAPSE LOSSES ================= -->
  <!-- Upper Branch: Patient-Masked NT-Xent -->
  <rect x="928" y="112" width="628" height="314" rx="14" fill="#F0FDFA" stroke="#0D9488" stroke-width="1.8" filter="url(#cardShadow)"/>
  <rect x="928" y="112" width="628" height="38" rx="14" fill="#0D9488"/>
  <rect x="928" y="136" width="628" height="14" fill="#0D9488"/>
  <text x="948" y="136" font-family="{FONT_SANS}" font-size="14" font-weight="700" fill="#FFFFFF">3A. Contrastive Alignment: Patient-Masked NT-Xent Loss</text>

  <!-- MLP Projection Box -->
  <rect x="948" y="180" width="166" height="122" rx="10" fill="#FFFFFF" stroke="#0D9488" stroke-width="1.5"/>
  <text x="1031" y="206" text-anchor="middle" font-family="{FONT_SANS}" font-size="12.5" font-weight="700" fill="#134E4A">Projection MLP g_φ</text>
  <text x="1031" y="228" text-anchor="middle" font-family="{FONT_MONO}" font-size="10.5" fill="#334155">Linear → BN → ReLU</text>
  <text x="1031" y="246" text-anchor="middle" font-family="{FONT_MONO}" font-size="10.5" fill="#334155">→ Linear → L2 Norm</text>
  <rect x="962" y="262" width="138" height="28" rx="6" fill="#CCFBF1"/>
  <text x="1031" y="280" text-anchor="middle" font-family="{FONT_MONO}" font-size="11" font-weight="700" fill="#0F766E">u_i, v_i ∈ S^(127)</text>

  <line x1="1114" y1="241" x2="1148" y2="241" stroke="#0D9488" stroke-width="2.2" marker-end="url(#arrowTeal)"/>

  <!-- Hypersphere Diagram -->
  <rect x="1154" y="166" width="382" height="240" rx="12" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.2"/>
  <circle cx="1264" cy="272" r="68" fill="#F8FAFC" stroke="#94A3B8" stroke-width="1.5" stroke-dasharray="4 3"/>
  <text x="1264" y="190" text-anchor="middle" font-family="{FONT_SANS}" font-size="11.5" font-weight="700" fill="#0F172A">Unit Hypersphere</text>

  <!-- Positive pair pulled together -->
  <circle cx="1244" cy="232" r="7.5" fill="#0D9488"/>
  <text x="1231" y="236" text-anchor="end" font-family="{FONT_MONO}" font-size="10.5" font-weight="700" fill="#0D9488">u_i</text>
  <circle cx="1284" cy="232" r="7.5" fill="#0D9488"/>
  <text x="1297" y="236" text-anchor="start" font-family="{FONT_MONO}" font-size="10.5" font-weight="700" fill="#0D9488">v_i</text>
  <path d="M 1254 232 L 1274 232" stroke="#0D9488" stroke-width="2.2"/>
  <text x="1264" y="250" text-anchor="middle" font-family="{FONT_SANS}" font-size="9.8" font-weight="700" fill="#0F766E">Pull (+)</text>

  <!-- Valid negatives pushed away -->
  <circle cx="1214" cy="312" r="6" fill="#DC2626"/>
  <circle cx="1314" cy="312" r="6" fill="#DC2626"/>
  <rect x="1192" y="346" width="144" height="20" rx="5" fill="#FEF2F2"/>
  <text x="1264" y="360" text-anchor="middle" font-family="{FONT_SANS}" font-size="9.8" font-weight="700" fill="#DC2626">Push Other Patients (−)</text>

  <!-- Masked same-patient false negative -->
  <circle cx="1264" cy="276" r="6.5" fill="#CBD5E1" stroke="#64748B" stroke-width="1.5"/>
  <line x1="1257" y1="269" x2="1271" y2="283" stroke="#475569" stroke-width="2"/>
  <line x1="1271" y1="269" x2="1257" y2="283" stroke="#475569" stroke-width="2"/>
  <rect x="1202" y="288" width="124" height="16" rx="4" fill="#F8FAFC"/>
  <text x="1264" y="300" text-anchor="middle" font-family="{FONT_SANS}" font-size="9.2" font-weight="700" fill="#475569">Same-Patient Masked</text>

  <!-- NT-Xent Formula & Legend -->
  <text x="1364" y="205" font-family="{FONT_SANS}" font-size="12" font-weight="700" fill="#134E4A">NT-Xent (τ = 0.15)</text>
  <text x="1364" y="228" font-family="{FONT_SANS}" font-size="11" fill="#334155">• Excludes same-patient</text>
  <text x="1372" y="244" font-family="{FONT_SANS}" font-size="11" fill="#334155">off-diagonals from</text>
  <text x="1372" y="260" font-family="{FONT_SANS}" font-size="11" fill="#334155">negative denominator.</text>
  <text x="1364" y="286" font-family="{FONT_SANS}" font-size="11" fill="#334155">• v2 Top-1 Retrieval:</text>
  <rect x="1364" y="296" width="156" height="26" rx="6" fill="#F0FDFA" stroke="#0D9488" stroke-width="1"/>
  <text x="1442" y="313" text-anchor="middle" font-family="{FONT_MONO}" font-size="11" font-weight="700" fill="#0F766E">61.3% → 98.0%</text>
  <text x="1364" y="346" font-family="{FONT_SANS}" font-size="10.5" font-weight="600" fill="#475569">(No epoch-3 shortcut!)</text>

  <!-- Lower Branch: Auxiliary Δt Head -->
  <rect x="928" y="446" width="628" height="238" rx="14" fill="#FFFBEB" stroke="#D97706" stroke-width="1.8" filter="url(#cardShadow)"/>
  <rect x="928" y="446" width="628" height="38" rx="14" fill="#D97706"/>
  <rect x="928" y="470" width="628" height="14" fill="#D97706"/>
  <text x="948" y="470" font-family="{FONT_SANS}" font-size="14" font-weight="700" fill="#FFFFFF">3B. Anti-Collapse Regularizer: Auxiliary Δt Temporal Head</text>

  <rect x="948" y="506" width="180" height="86" rx="10" fill="#FFFFFF" stroke="#D97706" stroke-width="1.5"/>
  <text x="1038" y="530" text-anchor="middle" font-family="{FONT_SANS}" font-size="12" font-weight="700" fill="#92400E">Temporal Difference</text>
  <text x="1038" y="553" text-anchor="middle" font-family="{FONT_MONO}" font-size="11" font-weight="700" fill="#0F172A">[z_t2 − z_t1,</text>
  <text x="1038" y="571" text-anchor="middle" font-family="{FONT_MONO}" font-size="11" font-weight="700" fill="#0F172A"> |z_t2 − z_t1|]</text>

  <line x1="1128" y1="549" x2="1158" y2="549" stroke="#D97706" stroke-width="2.2" marker-end="url(#arrowAmber)"/>

  <rect x="1164" y="506" width="160" height="86" rx="10" fill="#FFFFFF" stroke="#D97706" stroke-width="1.5"/>
  <text x="1244" y="530" text-anchor="middle" font-family="{FONT_SANS}" font-size="12" font-weight="700" fill="#92400E">MLP Head h_ψ</text>
  <text x="1244" y="552" text-anchor="middle" font-family="{FONT_MONO}" font-size="10.5" fill="#334155">Linear → LN → GELU</text>
  <text x="1244" y="572" text-anchor="middle" font-family="{FONT_MONO}" font-size="11" font-weight="700" fill="#D97706">→ Pred Δt̂</text>

  <line x1="1324" y1="549" x2="1354" y2="549" stroke="#D97706" stroke-width="2.2" marker-end="url(#arrowAmber)"/>

  <rect x="1360" y="506" width="176" height="86" rx="10" fill="#FFFFFF" stroke="#DC2626" stroke-width="1.5"/>
  <text x="1448" y="530" text-anchor="middle" font-family="{FONT_SANS}" font-size="12" font-weight="700" fill="#991B1B">Total SSL Loss</text>
  <text x="1448" y="553" text-anchor="middle" font-family="{FONT_MONO}" font-size="11" font-weight="700" fill="#0F172A">L_NTX + 0.5·L_Δt</text>
  <text x="1448" y="573" text-anchor="middle" font-family="{FONT_SANS}" font-size="10.5" fill="#475569">SmoothL1(Δt̂, Δt)</text>

  <!-- Key takeaway bar -->
  <rect x="948" y="612" width="588" height="52" rx="8" fill="#FFFFFF" stroke="#F59E0B" stroke-width="1.2"/>
  <text x="1242" y="634" text-anchor="middle" font-family="{FONT_SANS}" font-size="12" font-weight="700" fill="#92400E">
    Why? Pure SimCLR rewards z_t1 = z_t2 (erasing lesion growth).
  </text>
  <text x="1242" y="652" text-anchor="middle" font-family="{FONT_SANS}" font-size="11.5" fill="#78350F">
    Predicting Δt forces z_t2 − z_t1 to remain sensitive to longitudinal progression, then SimCLR heads are discarded.
  </text>
</svg>"""


def build_fig3_svg(assets: Dict[str, str]) -> str:
    """Figure 3: Downstream SiameseLongitudinalUNet3D (ResNet-18 & BraTS SegResNet) -> 3-State Evolution."""
    w, h = 1600, 780

    # Pyramid stages (4 visual tiers representing f0..f3/f4)
    tiers = [
        ("f₀ (Finest)", "ResNet: 64 | BraTS: 16 (1×)", 170),
        ("f₁", "ResNet: 64 | BraTS: 32", 268),
        ("f₂", "ResNet: 128 | BraTS: 64", 366),
        ("f₃ / f₄ (Bottleneck)", "ResNet: 512 | BraTS: 128", 464),
    ]
    pyramid_rows = []
    for idx, (stage_lbl, ch_lbl, y) in enumerate(tiers):
        # F_t1 + F_t2 -> Diff Fusion -> Skip or Bottleneck
        pyramid_rows.append(
            f"""
  <rect x="466" y="{y}" width="318" height="74" rx="10" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.3"/>
  <text x="480" y="{y+22}" font-family="{FONT_SANS}" font-size="12" font-weight="700" fill="#0F172A">{stage_lbl}</text>
  <text x="480" y="{y+40}" font-family="{FONT_MONO}" font-size="10.2" fill="#475569">{ch_lbl}</text>
  <rect x="480" y="{y+48}" width="118" height="18" rx="4" fill="#EFF6FF"/>
  <text x="539" y="{y+61}" text-anchor="middle" font-family="{FONT_MONO}" font-size="9.8" font-weight="700" fill="#1D4ED8">F_t1^(l), F_t2^(l)</text>

  <line x1="604" y1="{y+38}" x2="624" y2="{y+38}" stroke="#0D9488" stroke-width="2" marker-end="url(#arrowTeal)"/>

  <rect x="630" y="{y+10}" width="142" height="54" rx="8" fill="#F0FDFA" stroke="#0D9488" stroke-width="1.5"/>
  <text x="701" y="{y+29}" text-anchor="middle" font-family="{FONT_SANS}" font-size="11" font-weight="700" fill="#134E4A">Diff Fusion D^({idx})</text>
  <text x="701" y="{y+46}" text-anchor="middle" font-family="{FONT_MONO}" font-size="9.5" fill="#0F766E">[F_t2, ΔF, |ΔF|]</text>"""
        )

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">
  <rect width="{w}" height="{h}" fill="#FFFFFF"/>
  {svg_defs()}

  <!-- Header -->
  <text x="44" y="48" font-family="{FONT_SANS}" font-size="23" font-weight="800" fill="#0F172A">
    3. Downstream SiameseLongitudinalUNet3D &amp; 3-State MS Lesion Evolution Prediction
  </text>
  <text x="44" y="74" font-family="{FONT_SANS}" font-size="14" fill="#475569">
    Multi-Scale Temporal Differencing + FiLM(Δt) Conditioning · Pluggable MedicalNet ResNet-18 or MONAI BraTS SegResNet · Full-3D Sliding Window
  </text>
  <line x1="44" y1="90" x2="1556" y2="90" stroke="#E2E8F0" stroke-width="1.5"/>

  <!-- ================= STAGE 1: SIAMESE TWIN ENCODERS ================= -->
  <rect x="44" y="108" width="370" height="638" rx="14" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1.5" filter="url(#cardShadow)"/>
  <rect x="44" y="108" width="370" height="38" rx="14" fill="#2563EB"/>
  <rect x="44" y="132" width="370" height="14" fill="#2563EB"/>
  <text x="62" y="132" font-family="{FONT_SANS}" font-size="14" font-weight="700" fill="#FFFFFF">1. Siamese Twin Encoders (Frozen)</text>

  <!-- Visit t1 Card -->
  <clipPath id="clip_s1_t1"><rect x="64" y="168" width="128" height="150" rx="8"/></clipPath>
  <rect x="64" y="168" width="128" height="150" rx="8" fill="#0F172A" stroke="#334155" stroke-width="1.5"/>
  <image href="{assets['visit_t1_mask']}" x="64" y="168" width="128" height="150" preserveAspectRatio="xMidYMid slice" clip-path="url(#clip_s1_t1)"/>
  <rect x="70" y="174" width="98" height="20" rx="4" fill="#0F172A" fill-opacity="0.88"/>
  <text x="76" y="188" font-family="{FONT_SANS}" font-size="10.5" font-weight="700" fill="#FFFFFF">x_t1 (No Mask!)</text>

  <line x1="192" y1="243" x2="222" y2="243" stroke="#2563EB" stroke-width="2.2" marker-end="url(#arrowBlue)"/>

  <rect x="228" y="174" width="166" height="138" rx="10" fill="#EFF6FF" stroke="#2563EB" stroke-width="2"/>
  <text x="311" y="214" text-anchor="middle" font-family="{FONT_SANS}" font-size="13" font-weight="700" fill="#1E3A8A">Backbone f_θ</text>
  <text x="311" y="236" text-anchor="middle" font-family="{FONT_SANS}" font-size="11" fill="#1D4ED8">Frozen Phase A or</text>
  <text x="311" y="252" text-anchor="middle" font-family="{FONT_SANS}" font-size="11" fill="#1D4ED8">SimCLR-Adapted B</text>
  <rect x="248" y="268" width="126" height="24" rx="5" fill="#DBEAFE"/>
  <text x="311" y="284" text-anchor="middle" font-family="{FONT_MONO}" font-size="10.5" font-weight="700" fill="#1E40AF">&#123;F_t1^(l)&#125;</text>

  <!-- Shared Siamese Badge -->
  <line x1="311" y1="312" x2="311" y2="372" stroke="#2563EB" stroke-width="2" stroke-dasharray="4 3"/>
  <rect x="242" y="328" width="138" height="26" rx="13" fill="#FFFFFF" stroke="#2563EB" stroke-width="1.5"/>
  <text x="311" y="345" text-anchor="middle" font-family="{FONT_SANS}" font-size="11" font-weight="700" fill="#1E3A8A">Siamese Weights θ</text>

  <!-- Visit t2 Card -->
  <clipPath id="clip_s1_t2"><rect x="64" y="366" width="128" height="150" rx="8"/></clipPath>
  <rect x="64" y="366" width="128" height="150" rx="8" fill="#0F172A" stroke="#334155" stroke-width="1.5"/>
  <image href="{assets['visit_t2_flair']}" x="64" y="366" width="128" height="150" preserveAspectRatio="xMidYMid slice" clip-path="url(#clip_s1_t2)"/>
  <rect x="70" y="372" width="88" height="20" rx="4" fill="#0F172A" fill-opacity="0.88"/>
  <text x="76" y="386" font-family="{FONT_SANS}" font-size="10.5" font-weight="700" fill="#FFFFFF">x_t2 [4, 64³]</text>

  <line x1="192" y1="441" x2="222" y2="441" stroke="#2563EB" stroke-width="2.2" marker-end="url(#arrowBlue)"/>

  <rect x="228" y="372" width="166" height="138" rx="10" fill="#EFF6FF" stroke="#2563EB" stroke-width="2"/>
  <text x="311" y="412" text-anchor="middle" font-family="{FONT_SANS}" font-size="13" font-weight="700" fill="#1E3A8A">Backbone f_θ</text>
  <text x="311" y="434" text-anchor="middle" font-family="{FONT_SANS}" font-size="11" fill="#1D4ED8">Frozen Phase A or</text>
  <text x="311" y="450" text-anchor="middle" font-family="{FONT_SANS}" font-size="11" fill="#1D4ED8">SimCLR-Adapted B</text>
  <rect x="248" y="466" width="126" height="24" rx="5" fill="#DBEAFE"/>
  <text x="311" y="482" text-anchor="middle" font-family="{FONT_MONO}" font-size="10.5" font-weight="700" fill="#1E40AF">&#123;F_t2^(l)&#125;</text>

  <!-- Pluggable Backbones Comparison Card -->
  <rect x="64" y="536" width="330" height="190" rx="10" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.3"/>
  <text x="229" y="560" text-anchor="middle" font-family="{FONT_SANS}" font-size="12" font-weight="700" fill="#0F172A">Supported Modular Backbones</text>

  <rect x="78" y="572" width="302" height="66" rx="8" fill="#EFF6FF" stroke="#93C5FD" stroke-width="1"/>
  <text x="90" y="592" font-family="{FONT_SANS}" font-size="11.5" font-weight="700" fill="#1E3A8A">Track A: MedicalNet 3D ResNet-18</text>
  <text x="90" y="610" font-family="{FONT_SANS}" font-size="10.5" fill="#1E40AF">5 stages (64→512) · 1→4ch weight inflation</text>
  <text x="90" y="626" font-family="{FONT_SANS}" font-size="10.5" fill="#1E40AF">Med3D 23-dataset weights · 33.1M params</text>

  <rect x="78" y="646" width="302" height="68" rx="8" fill="#F0FDFA" stroke="#5EEAD4" stroke-width="1"/>
  <text x="90" y="666" font-family="{FONT_SANS}" font-size="11.5" font-weight="700" fill="#134E4A">Track B: MONAI BraTS SegResNet</text>
  <text x="90" y="684" font-family="{FONT_SANS}" font-size="10.5" fill="#0F766E">4 stages (16→128) · Full-res 1× stem · GroupNorm</text>
  <text x="90" y="700" font-family="{FONT_SANS}" font-size="10.5" fill="#0F766E">BraTS [PD, T1, T2, FLAIR] · 4.7M params</text>

  <!-- Arrows Stage 1 -> Stage 2 -->
  <line x1="414" y1="340" x2="442" y2="340" stroke="#475569" stroke-width="2.5" marker-end="url(#arrowSlate)"/>

  <!-- ================= STAGE 2: MULTI-SCALE DIFFERENCING + FiLM(Δt) ================= -->
  <rect x="448" y="108" width="354" height="638" rx="14" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1.5" filter="url(#cardShadow)"/>
  <rect x="448" y="108" width="354" height="38" rx="14" fill="#0D9488"/>
  <rect x="448" y="132" width="354" height="14" fill="#0D9488"/>
  <text x="466" y="132" font-family="{FONT_SANS}" font-size="14" font-weight="700" fill="#FFFFFF">2. Multi-Scale Difference &amp; FiLM(Δt)</text>

  {''.join(pyramid_rows)}

  <!-- FiLM Δt Block -->
  <rect x="466" y="556" width="318" height="106" rx="10" fill="#FFFBEB" stroke="#D97706" stroke-width="1.8"/>
  <text x="625" y="580" text-anchor="middle" font-family="{FONT_SANS}" font-size="12.5" font-weight="700" fill="#92400E">Time-Interval FiLM(Δt) Bottleneck</text>
  <text x="625" y="601" text-anchor="middle" font-family="{FONT_MONO}" font-size="11" font-weight="700" fill="#0F172A">
    D̃^(N) = (1 + γ(Δt)) ⊙ D^(N) + β(Δt)
  </text>
  <text x="625" y="624" text-anchor="middle" font-family="{FONT_SANS}" font-size="11" fill="#78350F">
    Scalar Δt = (t₂ − t₁)/4.0 modulates channel scale &amp; shift
  </text>
  <text x="625" y="644" text-anchor="middle" font-family="{FONT_SANS}" font-size="10.5" font-weight="600" fill="#B45309">
    ↑ Injects elapsed time directly into bottleneck features
  </text>
  <!-- Arrow from FiLM up to bottleneck D -->
  <line x1="701" y1="556" x2="701" y2="532" stroke="#D97706" stroke-width="2.2" marker-end="url(#arrowAmber)"/>

  <!-- Raw Full-Res Skip Callout -->
  <rect x="466" y="674" width="318" height="52" rx="8" fill="#FFFFFF" stroke="#334155" stroke-width="1.2"/>
  <text x="625" y="696" text-anchor="middle" font-family="{FONT_SANS}" font-size="11.5" font-weight="700" fill="#0F172A">Raw Full-Resolution Skip (1×)</text>
  <text x="625" y="714" text-anchor="middle" font-family="{FONT_MONO}" font-size="10.5" fill="#475569">Concat[x_t2, x_t2 − x_t1] → Sharpens plaque edges</text>

  <!-- Skip & Bottleneck Arrows Stage 2 -> Stage 3 -->
  <line x1="772" y1="207" x2="836" y2="207" stroke="#0D9488" stroke-width="2" marker-end="url(#arrowTeal)"/>
  <line x1="772" y1="305" x2="836" y2="305" stroke="#0D9488" stroke-width="2" marker-end="url(#arrowTeal)"/>
  <line x1="772" y1="403" x2="836" y2="403" stroke="#0D9488" stroke-width="2" marker-end="url(#arrowTeal)"/>
  <line x1="772" y1="501" x2="836" y2="501" stroke="#D97706" stroke-width="2.4" marker-end="url(#arrowAmber)"/>
  <path d="M 784 700 L 816 700 L 816 592 L 836 592" fill="none" stroke="#334155" stroke-width="2" stroke-dasharray="4 3" marker-end="url(#arrowSlate)"/>

  <!-- ================= STAGE 3: 3D U-NET DECODER & EVOLUTION MAP ================= -->
  <rect x="838" y="108" width="718" height="638" rx="14" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1.5" filter="url(#cardShadow)"/>
  <rect x="838" y="108" width="718" height="38" rx="14" fill="#1E293B"/>
  <rect x="838" y="132" width="718" height="14" fill="#1E293B"/>
  <text x="858" y="132" font-family="{FONT_SANS}" font-size="14" font-weight="700" fill="#FFFFFF">3. Regularized 3D Decoder, Sliding Window &amp; Evolution Output</text>

  <!-- Decoder Up-Blocks Stack (aligned with skip rows) -->
  <rect x="856" y="470" width="214" height="58" rx="9" fill="#FFFBEB" stroke="#D97706" stroke-width="1.6"/>
  <text x="963" y="494" text-anchor="middle" font-family="{FONT_SANS}" font-size="12" font-weight="700" fill="#92400E">Bottleneck D̃^(N)</text>
  <text x="963" y="513" text-anchor="middle" font-family="{FONT_MONO}" font-size="10.2" fill="#78350F">FiLM(Δt) Modulated</text>

  <line x1="963" y1="470" x2="963" y2="438" stroke="#475569" stroke-width="2" marker-end="url(#arrowSlate)"/>

  <rect x="856" y="372" width="214" height="58" rx="9" fill="#FFFFFF" stroke="#2563EB" stroke-width="1.5"/>
  <text x="963" y="396" text-anchor="middle" font-family="{FONT_SANS}" font-size="11.5" font-weight="700" fill="#1E3A8A">UpBlock 3 + Skip D^(2)</text>
  <text x="963" y="415" text-anchor="middle" font-family="{FONT_MONO}" font-size="10" fill="#475569">Trilinear · IN3d · Dropout3d</text>

  <line x1="963" y1="372" x2="963" y2="340" stroke="#475569" stroke-width="2" marker-end="url(#arrowSlate)"/>

  <rect x="856" y="274" width="214" height="58" rx="9" fill="#FFFFFF" stroke="#2563EB" stroke-width="1.5"/>
  <text x="963" y="298" text-anchor="middle" font-family="{FONT_SANS}" font-size="11.5" font-weight="700" fill="#1E3A8A">UpBlock 2 + Skip D^(1)</text>
  <text x="963" y="317" text-anchor="middle" font-family="{FONT_MONO}" font-size="10" fill="#475569">Trilinear · IN3d · Dropout3d</text>

  <line x1="963" y1="274" x2="963" y2="242" stroke="#475569" stroke-width="2" marker-end="url(#arrowSlate)"/>

  <rect x="856" y="176" width="214" height="58" rx="9" fill="#FFFFFF" stroke="#2563EB" stroke-width="1.5"/>
  <text x="963" y="200" text-anchor="middle" font-family="{FONT_SANS}" font-size="11.5" font-weight="700" fill="#1E3A8A">UpBlock 1 + Skip D^(0)</text>
  <text x="963" y="219" text-anchor="middle" font-family="{FONT_MONO}" font-size="10" fill="#475569">Trilinear · IN3d · Dropout3d</text>

  <!-- Full-res head & Loss box -->
  <rect x="856" y="558" width="214" height="68" rx="9" fill="#FFFFFF" stroke="#334155" stroke-width="1.5"/>
  <text x="963" y="582" text-anchor="middle" font-family="{FONT_SANS}" font-size="12" font-weight="700" fill="#0F172A">Full-Res Head (1×)</text>
  <text x="963" y="601" text-anchor="middle" font-family="{FONT_MONO}" font-size="10" fill="#475569">Logits M̂_t2 [B, 1, 64³]</text>
  <text x="963" y="616" text-anchor="middle" font-family="{FONT_SANS}" font-size="9.5" fill="#64748B">Dice + 2× Evolution Focal Loss</text>

  <!-- Connect UpBlock 1 -> Full-res Head -> Sliding Window -> Evolution Output -->
  <path d="M 1070 205 L 1094 205 L 1094 592 L 1076 592" fill="none" stroke="#2563EB" stroke-width="2" marker-end="url(#arrowBlue)"/>
  <line x1="963" y1="626" x2="963" y2="639" stroke="#2563EB" stroke-width="2" marker-end="url(#arrowBlue)"/>

  <!-- Sliding Window Inference Pill -->
  <rect x="856" y="644" width="214" height="82" rx="9" fill="#EFF6FF" stroke="#2563EB" stroke-width="1.3"/>
  <text x="963" y="668" text-anchor="middle" font-family="{FONT_SANS}" font-size="11.5" font-weight="700" fill="#1E3A8A">Full-3D Sliding Window</text>
  <text x="963" y="688" text-anchor="middle" font-family="{FONT_MONO}" font-size="10.2" fill="#1D4ED8">64³ ROI · 50% Overlap</text>
  <text x="963" y="706" text-anchor="middle" font-family="{FONT_MONO}" font-size="10.2" fill="#1D4ED8">Gaussian Blending → 181×217×181</text>

  <!-- Clean output flow arrow from Sliding Window -> Output Evolution Card -->
  <path d="M 1070 685 L 1110 685 L 1110 344 L 1130 344" fill="none" stroke="#DC2626" stroke-width="2.5" marker-end="url(#arrowRed)"/>

  <!-- Output Visualization Card (Real Predicted & GT Evolution Maps) -->
  <rect x="1136" y="168" width="400" height="558" rx="12" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.4"/>
  <text x="1336" y="196" text-anchor="middle" font-family="{FONT_SANS}" font-size="13.5" font-weight="800" fill="#0F172A">
    Post-Hoc 3-State Lesion Evolution (training01)
  </text>

  <!-- Real Predicted Evolution Image (Large) -->
  <clipPath id="clip_pred_ev"><rect x="1164" y="212" width="220" height="264" rx="10"/></clipPath>
  <rect x="1164" y="212" width="220" height="264" rx="10" fill="#0F172A" stroke="#DC2626" stroke-width="2.2"/>
  <image href="{assets['pred_evolution']}" x="1164" y="212" width="220" height="264" preserveAspectRatio="xMidYMid slice" clip-path="url(#clip_pred_ev)"/>
  <rect x="1172" y="220" width="142" height="22" rx="5" fill="#0F172A" fill-opacity="0.88"/>
  <text x="1180" y="235" font-family="{FONT_SANS}" font-size="11" font-weight="700" fill="#FFFFFF">Predicted Evolution</text>

  <!-- Real GT Evolution Thumbnail -->
  <clipPath id="clip_gt_ev"><rect x="1398" y="246" width="122" height="146" rx="8"/></clipPath>
  <rect x="1398" y="246" width="122" height="146" rx="8" fill="#0F172A" stroke="#475569" stroke-width="1.5"/>
  <image href="{assets['gt_evolution']}" x="1398" y="246" width="122" height="146" preserveAspectRatio="xMidYMid slice" clip-path="url(#clip_gt_ev)"/>
  <rect x="1404" y="252" width="96" height="18" rx="4" fill="#0F172A" fill-opacity="0.88"/>
  <text x="1410" y="265" font-family="{FONT_SANS}" font-size="9.5" font-weight="700" fill="#FFFFFF">Ground Truth</text>
  <text x="1459" y="410" text-anchor="middle" font-family="{FONT_SANS}" font-size="10.5" fill="#475569">Axial z = 97</text>
  <text x="1459" y="426" text-anchor="middle" font-family="{FONT_SANS}" font-size="10.5" fill="#475569">(t₁ → t₂)</text>

  <!-- 3-State Clinical Legend -->
  <rect x="1158" y="492" width="356" height="128" rx="10" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1.2"/>
  <text x="1174" y="516" font-family="{FONT_SANS}" font-size="12" font-weight="700" fill="#0F172A">Evolution Decomposition (M̂_t2 vs. M_t1)</text>

  <rect x="1174" y="530" width="16" height="16" rx="4" fill="#1E90FF"/>
  <text x="1198" y="543" font-family="{FONT_SANS}" font-size="11.5" font-weight="700" fill="#0F172A">Stable Plaque:</text>
  <text x="1308" y="543" font-family="{FONT_MONO}" font-size="11" fill="#334155">M_t1 ∩ M̂_t2</text>

  <rect x="1174" y="558" width="16" height="16" rx="4" fill="#FF2E4C"/>
  <text x="1198" y="571" font-family="{FONT_SANS}" font-size="11.5" font-weight="700" fill="#0F172A">New / Enlarging:</text>
  <text x="1308" y="571" font-family="{FONT_MONO}" font-size="11" fill="#334155">M̂_t2 ∖ M_t1</text>

  <rect x="1174" y="586" width="16" height="16" rx="4" fill="#00E676"/>
  <text x="1198" y="599" font-family="{FONT_SANS}" font-size="11.5" font-weight="700" fill="#0F172A">Shrinking / Resolved:</text>
  <text x="1332" y="599" font-family="{FONT_MONO}" font-size="11" fill="#334155">M_t1 ∖ M̂_t2</text>

  <!-- Benchmark Metrics Summary Pill -->
  <rect x="1158" y="634" width="356" height="76" rx="10" fill="#FEF2F2" stroke="#DC2626" stroke-width="1.3"/>
  <text x="1336" y="656" text-anchor="middle" font-family="{FONT_SANS}" font-size="11.5" font-weight="700" fill="#7F1D1D">
    Fold 0 Metrics (training01 · Human Ceiling = 0.734 Dice)
  </text>
  <text x="1336" y="677" text-anchor="middle" font-family="{FONT_MONO}" font-size="10.8" fill="#0F172A">
    ResNet-18 Phase A (v1): 0.739 t2 Dice · 0.834 Stable
  </text>
  <text x="1336" y="695" text-anchor="middle" font-family="{FONT_MONO}" font-size="10.8" fill="#0D9488">
    ResNet-18 Phase B (v2): 0.667 t2 Dice (+0.070 New/Enl)
  </text>
</svg>"""


def render_svg_to_png(svg_text: str, out_svg: Path, out_png: Path, width: int, height: int) -> None:
    """Save SVG and render a 2x Retina PNG using headless Google Chrome."""
    out_svg.write_text(svg_text, encoding="utf-8")

    html = f"""<!doctype html>
<html>
<head>
<meta charset="utf-8"/>
<style>
  * {{ margin: 0; padding: 0; box-sizing: border-box; }}
  html, body {{ width: {width}px; height: {height}px; background: #FFFFFF; overflow: hidden; }}
  svg {{ display: block; width: {width}px; height: {height}px; }}
</style>
</head>
<body>
{svg_text}
</body>
</html>"""

    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8") as tf:
        tf.write(html)
        html_path = Path(tf.name)

    try:
        subprocess.run(
            [
                "google-chrome",
                "--headless=new",
                "--disable-gpu",
                "--no-sandbox",
                f"--window-size={width},{height}",
                "--force-device-scale-factor=2",
                "--hide-scrollbars",
                f"--screenshot={out_png}",
                f"file://{html_path}",
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    finally:
        html_path.unlink(missing_ok=True)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    assets = ensure_real_mri_assets()

    specs = [
        ("fig1_data_slicing_lopo", build_fig1_svg(assets), 1600, 760),
        ("fig2_phase_b_simclr", build_fig2_svg(assets), 1600, 720),
        ("fig3_siamese_unet_evolution", build_fig3_svg(assets), 1600, 780),
    ]
    for stem, svg_text, w, h in specs:
        svg_p = FIG_DIR / f"{stem}.svg"
        png_p = FIG_DIR / f"{stem}.png"
        render_svg_to_png(svg_text, svg_p, png_p, w, h)
        im = Image.open(png_p)
        print(f"[OK] Generated {png_p.relative_to(REPO_ROOT)} ({im.size[0]}x{im.size[1]}) & {svg_p.name}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Build the GSB-195-19 practice evidence images exactly from the task card.

Outputs (under fixtures/):
  old_scan.png     64x64 mode-L "original scan" of the woven piece.
                   - warp guide strip: 16 code cells at pixels (16+j, 8),
                     j=0..15, curve s=4j, code=round(128+64 cos(2pi f s)).
                   - weft guide strip: 16 code cells at pixels (8, 16+j).
                   - fixed guide window box x[17..51], y[18..51] with its own
                     unrelated periodic engraving (the ordinary spectrum).
  support_mask.png separate monochrome detector-support mask (same size).
  return_scan.png  independent ordinary re-scan after the committed clamp move
                   (Nw=0, Nf=100 hundredths of a stage cell):
                   - stage ledger integer codes at (4,4)=Nw and (8,4)=Nf;
                   - shield opens only the two first guide cells:
                     warp (16,8) at s_w=0.00, weft (8,16) at s_f=1.00;
                   - one shared new-headlight grey offset b=+3; codes are the
                     rounded curve-plus-b values (well inside the +-10 window).

The chosen return truth (warp 1/16, weft 1/5, b=+3) is exercise ground truth
used ONLY to synthesize the image; verify.py reads the PNGs back and performs
the frequency/b explanation audit without importing these choices.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
FIX = HERE / "fixtures"
SIZE = 64
BG = 20

WARP_ANCHOR = (16, 8)     # (x, y) of j=0 warp cell
WEFT_ANCHOR = (8, 16)     # (x, y) of j=0 weft cell
N_SAMPLES = 16
STAGE_PITCH = 4           # stage cells between old samples
WIN_TL = (17, 18)
WIN_BR = (51, 51)

# Committed mount move (steps of 0.01 stage cell), total <= 100.
NW = 0                    # warp axis steps
NF = 100                  # weft axis steps
SW = NW / 100.0
SF = NF / 100.0
PROTECTED = "weft"

# Exercise ground truth for the synthesized return.
RETURN_TRUTH_WARP = 1 / 16
RETURN_TRUTH_WEFT = 1 / 5
RETURN_B = 3


def curve(f: float, s: float) -> float:
    return 128.0 + 64.0 * math.cos(2.0 * math.pi * f * s)


def round_half_up(x: float) -> int:
    return int(math.floor(x + 0.5))


def old_code(f: float, j: int) -> int:
    return round_half_up(curve(f, STAGE_PITCH * j))


def new_canvas(value: int = BG) -> "Image.Image":
    return Image.new("L", (SIZE, SIZE), value)


def paint_fixed_window(img: Image.Image) -> None:
    """Independent fixed guide engraving inside (17,18)-(51,51).

    Two incommensurate-ish periods (9 px along x, 11 px along y) plus a weak
    diagonal term; phases are arbitrary and never derived from the guide
    yarn curves, so its spectrum is a reference only.
    """
    px = img.load()
    x0, y0 = WIN_TL
    x1, y1 = WIN_BR
    for y in range(y0, y1 + 1):
        for x in range(x0, x1 + 1):
            v = (128.0
                 + 38.0 * math.cos(2 * math.pi * (x - x0) / 9.0)
                 + 22.0 * math.cos(2 * math.pi * (y - y0) / 11.0)
                 + 8.0 * math.cos(2 * math.pi * ((x - x0) + 2 * (y - y0)) / 13.0))
            px[x, y] = max(0, min(255, round_half_up(v)))


def build_old() -> Image.Image:
    img = new_canvas()
    paint_fixed_window(img)
    px = img.load()
    # Old scan was unshifted; render with the first candidate member of each
    # alias pair. The 4j sampling makes the pair members produce identical
    # integer codes, which verify.py confirms from the pixels.
    for j in range(N_SAMPLES):
        cw = old_code(1 / 16, j)       # warp strip: (16+j, 8)
        cf = old_code(1 / 20, j)       # weft strip: (8, 16+j)
        px[WARP_ANCHOR[0] + j, WARP_ANCHOR[1]] = cw
        px[WEFT_ANCHOR[0], WEFT_ANCHOR[1] + j] = cf
    return img


def build_support() -> Image.Image:
    """Independent support mask: white=supported (>=128 in the app).

    Covers the fixed window, both 16-cell strips (with a one-pixel margin),
    and the stage-ledger pixels (4,4)/(8,4) plus the two return first cells.
    A few detector corners are left unsupported to make the mask a real
    independent acquisition cover rather than a constant image.
    """
    mask = Image.new("L", (SIZE, SIZE), 255)
    px = mask.load()
    for y in range(0, 4):
        for x in range(60, 64):
            px[x, y] = 0
    for y in range(60, 64):
        for x in range(0, 4):
            px[x, y] = 0
    # Explicit task-relevant coverage rectangles (already white, stated for
    # the manifest/audit trail).
    regions = {
        "fixed_window": (WIN_TL[0], WIN_TL[1], WIN_BR[0], WIN_BR[1]),
        "warp_strip_band": (15, 7, 32, 9),
        "weft_strip_band": (7, 15, 9, 32),
        "stage_ledger": (3, 3, 9, 5),
    }
    for name, (x0, y0, x1, y1) in regions.items():
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                px[x, y] = 255
    mask.info["support_regions"] = json.dumps(regions, ensure_ascii=False)
    return mask


def build_return() -> tuple[Image.Image, dict]:
    img = new_canvas()
    px = img.load()
    # Stage ledger: integer grey codes = actual steps moved per axis.
    px[4, 4] = NW          # (x=4,y=4) -> warp axis steps
    px[8, 4] = NF          # (x=8,y=4) -> weft axis steps
    # Shield opens only the two first guide cells.
    c_w = round_half_up(curve(RETURN_TRUTH_WARP, SW) + RETURN_B)
    c_f = round_half_up(curve(RETURN_TRUTH_WEFT, SF) + RETURN_B)
    px[WARP_ANCHOR[0], WARP_ANCHOR[1]] = c_w
    px[WEFT_ANCHOR[0], WEFT_ANCHOR[1]] = c_f
    manifest_return = {
        "stage_marker_warp_xy": [4, 4], "stage_code_warp": NW,
        "stage_marker_weft_xy": [8, 4], "stage_code_weft": NF,
        "first_cell_warp_xy": list(WARP_ANCHOR),
        "first_cell_weft_xy": list(WEFT_ANCHOR),
        "s_warp": SW, "s_weft": SF,
        "truth_warp_freq": RETURN_TRUTH_WARP, "truth_weft_freq": RETURN_TRUTH_WEFT,
        "shared_b": RETURN_B,
        "warp_curve_unrounded": curve(RETURN_TRUTH_WARP, SW),
        "weft_curve_unrounded": curve(RETURN_TRUTH_WEFT, SF),
        "warp_code_written": c_w, "weft_code_written": c_f,
        "warp_residual_vs_band": c_w - curve(RETURN_TRUTH_WARP, SW) - RETURN_B,
        "weft_residual_vs_band": c_f - curve(RETURN_TRUTH_WEFT, SF) - RETURN_B,
    }
    return img, manifest_return


def main() -> None:
    FIX.mkdir(parents=True, exist_ok=True)
    old = build_old()
    support = build_support()
    ret, ret_manifest = build_return()
    old.save(FIX / "old_scan.png", format="PNG")
    support.save(FIX / "support_mask.png", format="PNG")
    ret.save(FIX / "return_scan.png", format="PNG")

    manifest = {
        "task": "gsb_solo_195_19",
        "canvas": {"width": SIZE, "height": SIZE, "mode": "L", "channels": 1},
        "old_scan": {
            "warp_anchor_xy": list(WARP_ANCHOR), "warp_direction": "+x",
            "weft_anchor_xy": list(WEFT_ANCHOR), "weft_direction": "+y",
            "samples": N_SAMPLES, "stage_pitch_cells": STAGE_PITCH,
            "jth_stage_coordinate": [STAGE_PITCH * j for j in range(N_SAMPLES)],
            "warp_candidates": ["1/16", "3/16"],
            "weft_candidates": ["1/20", "1/5"],
            "rendered_with_warp": "1/16 (codes identical to 3/16 at s=4j)",
            "rendered_with_weft": "1/20 (codes identical to 1/5 at s=4j)",
            "code_rule": "round_half_up(128 + 64*cos(2*pi*f*s))",
        },
        "fixed_guide_window": {"top_left_xy": list(WIN_TL), "bottom_right_xy": list(WIN_BR),
                               "note": "independent fixed engraving; spectrum reference only"},
        "support_mask": {"file": "support_mask.png", "threshold": "pixel>=128 supported"},
        "commitment": {
            "warp_steps": NW, "weft_steps": NF,
            "step_unit_stage_cells": 0.01,
            "warp_shift_stage_cells": SW, "weft_shift_stage_cells": SF,
            "total_steps": NW + NF, "total_step_limit": 100,
            "protected_axis": PROTECTED,
            "basis": "exhaustive region audit: no shift guarantees both; weft max gap 41.09 > warp 34.64",
        },
        "return_scan": ret_manifest,
        "files": ["old_scan.png", "support_mask.png", "return_scan.png", "manifest.json"],
    }
    (FIX / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                                       encoding="utf-8")
    print("wrote", FIX)
    print("return codes: warp c_w =", ret_manifest["warp_code_written"],
          " weft c_f =", ret_manifest["weft_code_written"],
          " markers =", (NW, NF), " b =", RETURN_B)


if __name__ == "__main__":
    main()

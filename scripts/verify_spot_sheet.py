#!/usr/bin/env python3
"""Standalone verification for the shift handover spot sheet generator.

Run with isolated Python against a temporary frame set; it never touches a
production data directory::

    python3 -I scripts/verify_spot_sheet.py
"""

import os
import sys
import tempfile
from io import BytesIO
from pathlib import Path

# Isolated mode (-I) ignores PYTHONPATH; accept an explicit package directory
# through the harness environment variable while the script directory itself
# is always added so the local weavefolio package imports.
_extra = os.environ.get("VERIFY_SITE_PACKAGES")
if _extra:
    sys.path.insert(0, _extra)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from PIL import Image

from weavefolio.colour import inspect_point
from weavefolio.frame import Frame, Scene
from weavefolio.spot_sheet import (
    FULL_TEXTURE, MIN_WINDOW, PARTIAL_TEXTURE, TOTAL_CAPACITY, TRUE_MISSING,
    DEFERRED, build_handoff, centered_box, classify, handover_sheet,
    largest_centered_window, render_handoff_png, replay_spots,
)
from weavefolio.values import InputError


def scene():
    return Scene.read({
        "name": "Verification frame", "orientation": "upright", "light_mode": "reflected",
        "specimen_kind": "fabric-stock", "specimen_part": "woven-field",
        "mm_per_pixel": 0.1, "notes": "synthetic verification frame",
    }, synthetic=True)


def make_frame(height=80, width=120):
    rng = np.random.default_rng(7)
    rgb = rng.integers(40, 220, size=(height, width, 3), dtype=np.uint8)
    valid = np.ones((height, width), dtype=bool)
    return Frame(rgb, valid, scene())


def spot(frame, x, y, title, aperture=0):
    observed = inspect_point(frame, x, y, aperture)
    return {"id": f"spot-{title}", "title": title, "x": x, "y": y,
            "observed": observed, "notes": ""}


def check(condition, message):
    if not condition:
        raise AssertionError(message)
    print("ok -", message)


def window_rules():
    frame = make_frame()
    check(largest_centered_window(frame, 60, 40) == 11, "interior point returns full 11x11 window")
    check(largest_centered_window(frame, 2, 40) == 5, "near left edge returns edge-limited odd window 5x5")
    check(largest_centered_window(frame, 1, 40) == 3, "one pixel from edge still keeps complete 3x3")
    check(largest_centered_window(frame, 0, 40) == 1, "on the edge no 3x3 exists, window is 1 (deferred)")
    frame.valid[40, 60] = False
    check(largest_centered_window(frame, 60, 40) == 0, "unsupported centre returns 0 (true missing)")
    frame.valid[:] = True
    frame.valid[39:42, 59] = False
    window = largest_centered_window(frame, 60, 40)
    check(window == 1, "a gap inside the neighbourhood blocks every 3x3, window is 1 (deferred)")
    check(classify(11) == FULL_TEXTURE and classify(5) == PARTIAL_TEXTURE,
          "classify maps 11 to full texture and 5 to partial")
    check(classify(1) == DEFERRED and classify(0) == TRUE_MISSING,
          "classify maps 1 to deferred and 0 to true missing")


def handover_categories():
    frame = make_frame()
    spots = [
        spot(frame, 60, 40, "interior-full"),
        spot(frame, 2, 40, "edge-partial"),
        spot(frame, 0, 40, "edge-deferred"),
    ]
    frame.valid[40, 90] = False
    spots.append(spot(frame, 90, 40, "gap-missing"))
    manifest = build_handoff(frame, spots)
    by_id = {row["id"]: row for row in manifest["spots"]}
    check(by_id["spot-interior-full"]["category"] == FULL_TEXTURE, "interior spot delivered as full texture")
    check(by_id["spot-interior-full"]["complete_window"] == 11, "full texture reports 11x11 window")
    check(by_id["spot-edge-partial"]["category"] == PARTIAL_TEXTURE, "edge spot with 5x5 delivered as partial")
    check(by_id["spot-edge-deferred"]["category"] == DEFERRED, "edge spot without 3x3 deferred to next sheet")
    check(by_id["spot-gap-missing"]["category"] == TRUE_MISSING, "unsupported centre is a true missing gap")
    check(by_id["spot-gap-missing"]["slot"] is None, "true missing occupies no print position")
    check(by_id["spot-edge-deferred"]["slot"] is None, "deferred spot occupies no print position")
    check(manifest["counts"]["delivered"] == 2, "exactly two spots are delivered")
    check(manifest["counts"][FULL_TEXTURE] == 1 and manifest["counts"][PARTIAL_TEXTURE] == 1,
          "counts split full vs partial correctly")
    check(manifest["counts"]["positions_used"] == 2, "two print positions used")
    check(all(row["replay_matches"] for row in manifest["spots"]), "every re-read matches the stored reading")
    check(all(row["original_reading"]["x"] == row["re_reading"]["x"] for row in manifest["spots"]),
          "manifest keeps both original and re-read observations")


def shared_tile():
    frame = make_frame()
    # Several saved origins may resolve to one identical fixed source patch
    # (duplicate marks on the same weave location); they must share one position.
    spots = [spot(frame, 60, 40, "alpha"), spot(frame, 60, 40, "beta")]
    first_box = None
    for item in spots:
        box = centered_box(frame, item["x"], item["y"], 11)
        check(first_box is None or box == first_box, "test fixtures share one 11x11 source box")
        first_box = box
    manifest = build_handoff(frame, spots)
    check(manifest["counts"]["positions_used"] == 1, "spots reading an identical patch take one position")
    slot = manifest["slots"][0]
    check(slot["spot_ids"] == ["spot-alpha", "spot-beta"], "shared position lists both spot ids")
    check(manifest["spots"][0]["slot"] == manifest["spots"][1]["slot"], "both spots trace to the same slot code")

    # Any shifted centre reads a different integer window and takes its own position.
    spots.append(spot(frame, 63, 40, "gamma"))
    manifest = build_handoff(frame, spots)
    check(manifest["counts"]["positions_used"] == 2, "a distinct patch takes a separate position")


def solidity_never_invents():
    frame = make_frame()
    frame.valid[40, 61] = False  # hole inside what would be the 11x11 window
    record_window = largest_centered_window(frame, 60, 40)
    check(record_window < MIN_WINDOW, "an interior gap prevents a solid 3x3 instead of printing the gap as weave")
    frame.valid[:] = True
    # Hole immediately beside the centre: centre stays measured, but every 3x3
    # window around it reaches the hole, so nothing solid can be handed over.
    frame.valid[39:42, 61] = False
    check(largest_centered_window(frame, 60, 40) == 1, "a neighbouring hole defers the spot rather than mosaicking")


def capacity_overflow():
    frame = make_frame(height=260, width=260)
    spots = []
    # Spaced far enough apart that every full 11x11 patch is unique.
    for index in range(TOTAL_CAPACITY + 4):
        x = 6 + (index % 21) * 12
        y = 6 + (index // 21) * 12
        spots.append(spot(frame, x, y, f"n{index:03d}"))
    manifest = build_handoff(frame, spots)
    check(manifest["counts"]["positions_used"] == TOTAL_CAPACITY, "no more than 450 positions are filled")
    overflow = [row for row in manifest["spots"] if row["category"] == DEFERRED and row["slot"] is None]
    check(len(overflow) == 4, "spots beyond capacity are deferred with a full-plate reason")
    check(all("next sheet" in row["reason"] for row in overflow), "overflow reason points to the next sheet")
    codes = [slot["code"] for slot in manifest["slots"]]
    check(len(set(codes)) == len(codes), "slot codes are unique")
    check(any(code.startswith("B") for code in codes), "positions span both plates A and B")


def capacity_keeps_full_texture_first():
    frame = make_frame(height=120, width=120)
    spots = []
    # Interior full-texture origins, spaced to keep unique 11x11 patches.
    for index in range(40):
        x = 12 + (index % 8) * 12
        y = 12 + (index // 8) * 12
        spots.append(spot(frame, x, y, f"full{index:02d}"))
    # Edge origins can only keep a 3x3/5x5 solid read.
    for index in range(8):
        spots.append(spot(frame, 1, 8 + index * 12, f"part{index:02d}"))
    manifest = build_handoff(frame, spots)
    full_delivered = sum(1 for row in manifest["spots"]
                         if row["category"] == FULL_TEXTURE and row["slot"] is not None)
    partial_delivered = sum(1 for row in manifest["spots"]
                            if row["category"] == PARTIAL_TEXTURE and row["slot"] is not None)
    check(full_delivered == 40, "every full 11x11 origin keeps its position before partials are placed")
    check(partial_delivered == 8, "partial solid reads fill the remaining positions")
    check(manifest["counts"]["positions_used"] == 48, "full and partial positions together match used count")
    slot_indices = {slot["code"]: slot["index"] for slot in manifest["slots"]}
    full_indexes = [slot_indices[row["slot"]] for row in manifest["spots"]
                    if row["category"] == FULL_TEXTURE]
    partial_indexes = [slot_indices[row["slot"]] for row in manifest["spots"]
                       if row["category"] == PARTIAL_TEXTURE]
    check(max(full_indexes) < min(partial_indexes),
          "full 11x11 textures are placed before smaller solid reads")


def render_output():
    frame = make_frame()
    spots = [spot(frame, 60, 40, "full"), spot(frame, 2, 40, "partial"), spot(frame, 0, 40, "deferred")]
    data, manifest = handover_sheet(frame, spots)
    image = Image.open(BytesIO(data))
    check(image.format == "PNG", "handover renders a PNG")
    check(image.width >= 600 and image.height >= 1200, "two 15x15 plates and manifest fit on one tall sheet")
    rendered = np.asarray(image.convert("RGB"))
    check(np.unique(rendered.reshape(-1, 3), axis=0).shape[0] > 20, "rendered sheet contains real image content")
    # Determinism: rebuilding yields identical bytes.
    again, _ = handover_sheet(frame, spots)
    check(again == data, "the same inputs reproduce an identical handover sheet")
    # Direct renderer accepts a prebuilt manifest.
    check(isinstance(render_handoff_png(frame, manifest), bytes), "render_handoff_png returns PNG bytes")


def replay_and_empty():
    frame = make_frame()
    spots = [spot(frame, 60, 40, "r0", aperture=2)]
    report = replay_spots(frame, spots)
    check(report["all_match"] is True and report["observations"][0]["matches"], "replay confirms a stored reading")
    # Tamper with the stored observation to prove mismatch is surfaced.
    tampered = [dict(spots[0])]
    tampered[0]["observed"] = {**spots[0]["observed"], "valid": spots[0]["observed"]["valid"] + 1}
    report = replay_spots(frame, tampered)
    check(report["observations"][0]["matches"] is False, "replay flags a reading that no longer reproduces")
    try:
        build_handoff(frame, [])
    except InputError as exc:
        check("at least one" in str(exc).lower(), "an empty spot list is rejected with guidance")
    else:
        raise AssertionError("empty spot list should raise InputError")


def source_box_traceability():
    frame = make_frame()
    spots = [spot(frame, 60, 40, "trace")]
    manifest = build_handoff(frame, spots)
    slot = manifest["slots"][0]
    left, top, right, bottom = slot["source_box"]
    check((right - left, bottom - top) == (11, 11), "full tile source box is an exact 11x11 detector region")
    check(frame.valid[top:bottom, left:right].all(), "every pixel in a delivered box is measured support")
    check((left + 5, top + 5) == (60, 40), "source box centre resolves back to the saved spot pixel")


def main():
    window_rules()
    handover_categories()
    shared_tile()
    solidity_never_invents()
    capacity_overflow()
    capacity_keeps_full_texture_first()
    render_output()
    replay_and_empty()
    source_box_traceability()
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "handoff.png"
        frame = make_frame()
        data, _ = handover_sheet(frame, [spot(frame, 60, 40, "smoke")])
        target.write_bytes(data)
        check(target.stat().st_size > 1000, f"sheet written to isolated temp file ({target})")
    print("\nAll spot sheet verification checks passed.")


if __name__ == "__main__":
    main()

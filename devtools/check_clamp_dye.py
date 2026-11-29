#!/usr/bin/env python3
"""Standalone checks for the clamp-dye fold planner (run with python3 -I)."""
import sys
sys.path.insert(0, "/workspace")

import numpy as np
from weavefolio.frame import Frame, Scene
from weavefolio.clamp_dye import (
    read_pattern, plan_orders, select_order, clamp_dye_order, clamp_dye_repeat,
    _fold_specs, apply_folds, unfolded_layout, FLOWER, GROUND, WHITE, INDIGO,
)
from weavefolio.colour import rgb_lab


def make_frame(grid, cell=8, missing=()):
    """grid: list of rows of 'W' flower / 'B' ground; missing cells have no support."""
    rows = len(grid)
    cols = len(grid[0])
    h, w = rows * cell, cols * cell
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    valid = np.ones((h, w), dtype=bool)
    # Light flower (near white) vs dark ground (near navy). Tune so Lab L straddles 65.
    for r, line in enumerate(grid):
        for c, ch in enumerate(line):
            color = np.array([235, 232, 220], dtype=np.uint8) if ch == "W" else np.array([40, 55, 95], dtype=np.uint8)
            rgb[r * cell:(r + 1) * cell, c * cell:(c + 1) * cell] = color
    for r, c in missing:
        valid[r * cell:(r + 1) * cell, c * cell:(c + 1) * cell] = False
    scene = Scene.read({
        "name": "synthetic", "orientation": "upright", "light_mode": "reflected",
        "instrument": "test", "specimen_kind": "fabric-stock", "specimen_part": "woven-field",
        "mm_per_pixel": .1, "captured_at": "2026-11-29T00:00:00+00:00",
    }, synthetic=True)
    frame = Frame(rgb, valid, scene)
    lab = rgb_lab(rgb)
    light_cells = [(r, c) for r, line in enumerate(grid) for c, ch in enumerate(line) if ch == "W"]
    dark_cells = [(r, c) for r, line in enumerate(grid) for c, ch in enumerate(line) if ch == "B"]
    if light_cells:
        lr, lc = light_cells[0]
        l_white = np.median(lab[lr * cell:(lr + 1) * cell, lc * cell:(lc + 1) * cell, 0])
    else:
        l_white = 100.0
    if dark_cells:
        dr, dc = dark_cells[0]
        l_ground = np.median(lab[dr * cell:(dr + 1) * cell, dc * cell:(dc + 1) * cell, 0])
    else:
        l_ground = 0.0
    print(f"  Lab L flower={l_white:.1f} ground={l_ground:.1f}")
    assert (not light_cells or l_white >= 65) and (not dark_cells or l_ground < 65)
    return frame


def check_fold_coverage():
    """Every legal fold must keep all original cells inside the final rectangle, bijectively per layer."""
    for rows, cols in ((4, 4), (5, 5), (6, 8), (3, 7), (8, 3), (2, 2), (1, 6), (6, 1)):
        for folds in _fold_specs(rows, cols):
            positions, h, w = apply_folds(rows, cols, folds)
            assert len(positions) == rows * cols
            assert all(0 <= r < h and 0 <= c < w for r, c in positions), (rows, cols, folds)
            # every final cell keeps fabric; flap folds make uneven depths
            counts = {}
            for pos in positions:
                key = (int(pos[0]), int(pos[1]))
                counts[key] = counts.get(key, 0) + 1
            assert set(counts.keys()) == {(r, c) for r in range(h) for c in range(w)}, (rows, cols, folds)
            assert sum(counts.values()) == rows * cols
            assert min(counts.values()) >= 1
    print("fold coverage: OK")


def check_unfolded_all_flowers():
    """Every flower cell must be white in the opened layout for every frontier plan."""
    grids = [
        ["W", "B"],
        ["W", "B", "W", "B"],
        ["W", "W", "B", "B"],
        ["W", "B", "B"] * 2,
        [["B"] * 6, ["W"] * 6, ["B"] * 6, ["W"] * 6],
        [["W", "B", "W"], ["B", "W", "B"], ["W", "B", "W"]],
    ]
    for grid in grids:
        frame = make_frame(grid)
        pattern, frontier, all_plans, _ = plan_orders(frame, {"cell_px": 8})
        flower_positions = {(c["row"], c["column"]) for c in pattern["cells"] if c["kind"] == FLOWER}
        ground_positions = {(c["row"], c["column"]) for c in pattern["cells"] if c["kind"] == GROUND}
        for plan in all_plans:
            layout = unfolded_layout(pattern, plan)
            for cell in layout:
                pos = (cell["row"], cell["column"])
                if pos in flower_positions:
                    assert cell["result"] == WHITE, (grid, plan["folds"], pos)
                if cell["result"] == WHITE and pos in ground_positions:
                    assert any(e["row"] == cell["row"] and e["column"] == cell["column"]
                               for e in plan["extra_white_cells"])
            assert plan["kept_indigo_count"] + plan["extra_white_count"] == len(ground_positions)
        # frontier entries are non-dominated pairs
        pairs = [(p["clamp_count"], p["extra_white_count"]) for p in frontier]
        for i, a in enumerate(pairs):
            for j, b in enumerate(pairs):
                if i != j:
                    assert not (b[0] <= a[0] and b[1] <= a[1] and b != a), (pairs, a, b)
        print(f"grid {len(grid)}x{len(grid[0])}: frontier {sorted(pairs)}")
    print("unfolded coverage + pareto: OK")


def check_hand_case():
    """2x2 with one flower: no-fold needs 1 clamp, 0 extra white; that must be the frontier minimum."""
    frame = make_frame([["W", "B"], ["B", "B"]])
    pattern, chosen, frontier, layout = select_order(frame, {"cell_px": 8})
    print("2x2 single-flower frontier:", [(p["clamp_count"], p["extra_white_count"], p["fold_count"]) for p in frontier])
    assert chosen["clamp_count"] == 1
    assert chosen["extra_white_count"] == 0
    assert chosen["fold_count"] == 0
    whites = [(c["row"], c["column"]) for c in layout if c["result"] == WHITE]
    assert whites == [(0, 0)]


def check_symmetric_flowers():
    """4x4 with flowers at the four corners: one horizontal+vertical fold merges them into 1 clamp."""
    grid = [
        ["W", "B", "B", "W"],
        ["B", "B", "B", "B"],
        ["B", "B", "B", "B"],
        ["W", "B", "B", "W"],
    ]
    frame = make_frame(grid)
    pattern, chosen, frontier, layout = select_order(frame, {"cell_px": 8})
    print("corners frontier:", [(p["clamp_count"], p["extra_white_count"], p["fold_count"]) for p in frontier])
    best = frontier[0]
    assert best["clamp_count"] == 1, best
    # all four corners map onto the single clamped final cell
    clamp_target = (best["clamps"][0]["row"], best["clamps"][0]["column"])
    corner_targets = {tuple(chosen["placement"][f"{r},{c}"]) for r, c in ((0, 0), (0, 3), (3, 0), (3, 3))}
    assert corner_targets == {clamp_target}, corner_targets
    # extra whites: none, since corner stacks contain only flowers
    assert best["extra_white_count"] == 0


def check_missing_cells():
    frame = make_frame([["W", "B"], ["B", "B"]], missing=((1, 1),))
    pattern = read_pattern(frame, {"cell_px": 8})
    assert pattern["missing_cells"] == [{"row": 1, "column": 1}]
    assert pattern["counts"]["unmeasured"] == 1
    # missing cell behaves like a flower for clamp coverage
    _, frontier, all_plans, _ = plan_orders(frame, {"cell_px": 8})
    for plan in all_plans:
        layout = unfolded_layout(pattern, plan)
        target = next(c for c in layout if c["row"] == 1 and c["column"] == 1)
        assert target["result"] == WHITE
    report, arrays = clamp_dye_order(frame, {"cell_px": 8})
    assert report["statistics"]["unmeasured_cells"] == 1
    print("missing cells: OK", report["missing_original_measurements"])


def check_repeat():
    grid = [
        ["W", "B", "B", "W"],
        ["B", "B", "B", "B"],
        ["B", "B", "B", "B"],
        ["W", "B", "B", "W"],
    ]
    frame = make_frame(grid)
    report, arrays = clamp_dye_order(frame, {"cell_px": 8})
    guide = report["guidance"]
    # Perfect repeat: same pattern
    good, _ = clamp_dye_repeat(frame, frame, {"clamp_finding": guide, "rack_clamp_count": guide["clamp_count"]})
    print("repeat good:", good["decision"])
    assert good["decision"]["usable"]
    # Bad repeat: an independently clamped flower came out indigo. Use a draft
    # whose chosen order leaves that flower alone in its clamp.
    single_grid = [["W", "B"], ["B", "B"]]
    single = make_frame(single_grid)
    order2, _ = clamp_dye_order(single, {"cell_px": 8})
    guide2 = order2["guidance"]
    assert order2["statistics"]["clamp_count"] == 1
    target = (0, 0)
    bad_grid = [row[:] for row in single_grid]
    bad_grid[target[0]][target[1]] = "B"
    bad = make_frame(bad_grid)
    check, _ = clamp_dye_repeat(single, bad, {"clamp_finding": guide2, "rack_clamp_count": guide2["clamp_count"]})
    print("repeat bad:", check["decision"], "wrong:", check["dyed_wrong_cells"])
    assert not check["decision"]["usable"]
    assert check["statistics"]["flower_failures"] == 1
    assert any(c["row"] == target[0] and c["column"] == target[1] for c in check["dyed_wrong_cells"])
    # Too many clamps on the rack
    over, _ = clamp_dye_repeat(frame, frame, {"clamp_finding": guide, "rack_clamp_count": guide["clamp_count"] + 2})
    assert not over["decision"]["usable"] and over["decision"]["rack_clamp_count_over"]
    print("repeat checks: OK")


if __name__ == "__main__":
    check_fold_coverage()
    check_unfolded_all_flowers()
    check_hand_case()
    check_symmetric_flowers()
    check_missing_cells()
    check_repeat()
    print("ALL CHECKS PASSED")

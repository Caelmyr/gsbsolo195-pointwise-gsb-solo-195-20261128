"""Folded square-clamp resist-dye orders for whole-grid fabric stock patterns.

The pattern is a rectangular grid of original cells (eight original detector
pixels per cell by default).  Each measured cell is either a flower that must
stay white (Lab lightness at or above the white floor) or an indigo ground cell
that is meant to take the dye (lightness below the floor).  At most two folds
are allowed; every fold flips one side of a complete row or column seam of the
currently folded stack, and the flipped side must land entirely on fabric that
already exists on the other side.  Square clamps are placed only after all
folds are settled: a clamp protects every layer stacked on one final cell, and
every other final cell is dyed indigo.
"""
import numpy as np

from .colour import rgb_lab
from .frame_receipt import same_grid
from .values import InputError, integer, value_range


FLOWER = "flower"
GROUND = "ground"
UNMEASURED = "unmeasured"
WHITE = "white"
INDIGO = "indigo"

_KIND_CODE = {FLOWER: 1, GROUND: 2, UNMEASURED: 3}
_ZONE_NAMES = ("top-edge", "corner", "bottom-edge", "side-edge", "interior")
_ZONE_CODE = {name: index for index, name in enumerate(_ZONE_NAMES)}
_CARE_WEIGHT = np.array([4, 3, 2, 1, 0], dtype=np.int32)


def _cell_px(options):
    return integer(options.get("cell_px", 8), "Width of each original pattern cell", 3, 120)


def _light_floor(options):
    return value_range(options.get("white_light_floor", 65.0), "Lab lightness of the white floor", 0.0, 100.0)


def read_pattern(frame, options):
    """Classify every whole cell on the upright original grid.

    Returns a dict of grid dimensions, cell rows (row-major), the number of
    each cell kind and the list of cells that lack original measurements.
    """
    step = _cell_px(options)
    floor = _light_floor(options)
    height, width = frame.shape
    rows = height // step
    columns = width // step
    if rows < 1 or columns < 1:
        raise InputError("The fabric stock grid is smaller than one original pattern cell.")
    lab = rgb_lab(frame.rgb)
    cells = []
    missing = []
    counts = {FLOWER: 0, GROUND: 0, UNMEASURED: 0}
    for row in range(rows):
        line = []
        for column in range(columns):
            y, x = row * step, column * step
            patch = np.s_[y : y + step, x : x + step]
            observed = frame.valid[patch]
            measured = int(observed.sum())
            if not measured:
                kind = UNMEASURED
                lightness = None
                missing.append({"row": row, "column": column})
                counts[UNMEASURED] += 1
            else:
                lightness = float(np.median(lab[patch][observed, 0]))
                kind = FLOWER if lightness >= floor else GROUND
                counts[kind] += 1
            line.append({
                "row": row, "column": column,
                "original_x": x, "original_y": y,
                "observed_sites": measured,
                "median_lightness": round(lightness, 3) if lightness is not None else None,
                "kind": kind,
            })
        cells.extend(line)
    return {
        "rows": rows, "columns": columns, "cell_px": step, "white_light_floor": floor,
        "cells": cells, "missing_cells": missing, "counts": counts,
    }


def _kind_and_zone_arrays(pattern):
    """Precomputed per-cell kind codes and wear-zone codes."""
    rows, columns = pattern["rows"], pattern["columns"]
    codes = np.fromiter(
        (_KIND_CODE[cell["kind"]] for cell in pattern["cells"]), dtype=np.int8, count=rows * columns
    )
    zone_codes = np.full(rows * columns, _ZONE_CODE["interior"], dtype=np.int8)
    original_rows = np.arange(rows * columns) // columns
    original_cols = np.arange(rows * columns) % columns
    top = original_rows == 0
    bottom = original_rows == rows - 1
    left = original_cols == 0
    right = original_cols == columns - 1
    zone_codes[top | bottom | left | right] = _ZONE_CODE["side-edge"]
    zone_codes[top] = _ZONE_CODE["top-edge"]
    zone_codes[bottom] = _ZONE_CODE["bottom-edge"]
    zone_codes[(top | bottom) & (left | right)] = _ZONE_CODE["corner"]
    return codes, zone_codes


def _fold_specs(rows, columns):
    """Enumerate every legal zero-, one- or two-fold sequence.

    Each fold flips the smaller side of a complete row or column seam of the
    current stack, so the flipped layers always land inside the surviving
    rectangle.  A spec records the fold actions only; the geometry is applied
    vectorially by :func:`apply_folds`.
    """
    specs = [[]]

    def options(height, width):
        for axis, span in (("row", height), ("column", width)):
            for seam in range(1, span):
                side = "before" if seam <= span - seam else "after"
                yield axis, seam, side, min(seam, span - seam)

    def advance(height, width, history):
        grown = []
        for axis, seam, side, flipped in options(height, width):
            action = {
                "fold": len(history) + 1, "axis": axis, "seam_before": seam,
                "flipped_side": side, "flipped_span": flipped,
                "rows_before": height, "columns_before": width,
            }
            if axis == "row":
                new_height = height - seam if side == "before" else seam
                new_width = width
            else:
                new_height = height
                new_width = width - seam if side == "before" else seam
            action.update({"rows_after": new_height, "columns_after": new_width})
            record = history + [action]
            specs.append(record)
            grown.append((record, new_height, new_width))
        return grown

    first = advance(rows, columns, [])
    for history, height, width in first:
        advance(height, width, history)
    return specs


def apply_folds(rows, columns, folds, base=None):
    """Final (row, column) of every original cell after the given fold actions."""
    if base is None:
        positions = np.dstack(np.mgrid[0:rows, 0:columns]).reshape(-1, 2).astype(np.int32)
    else:
        positions = base.copy()
    final_rows, final_columns = rows, columns
    for fold in folds:
        seam = fold["seam_before"]
        axis_index = 0 if fold["axis"] == "row" else 1
        coordinate = positions[:, axis_index]
        if fold["flipped_side"] == "before":
            moving = coordinate < seam
            coordinate = np.where(moving, 2 * seam - coordinate - 1, coordinate) - seam
            if fold["axis"] == "row":
                final_rows -= seam
            else:
                final_columns -= seam
        else:
            moving = coordinate >= seam
            coordinate = np.where(moving, 2 * seam - coordinate - 1, coordinate)
            if fold["axis"] == "row":
                final_rows = seam
            else:
                final_columns = seam
        positions[:, axis_index] = coordinate
    return positions, final_rows, final_columns


def _evaluate_vectorized(pattern, folds, codes, zone_codes, base):
    """Score one folding sequence with array-wide stack arithmetic.

    Only compact arrays and counts are produced; the worker-facing clamp and
    cell lists are materialized later for the handful of frontier orders.
    """
    rows, columns = pattern["rows"], pattern["columns"]
    positions, final_rows, final_columns = apply_folds(rows, columns, folds, base)
    cell_count = rows * columns
    flat = positions[:, 0] * final_columns + positions[:, 1]
    flower_hits = np.bincount(flat, weights=(codes == _KIND_CODE[FLOWER]), minlength=cell_count)
    gap_hits = np.bincount(flat, weights=(codes == _KIND_CODE[UNMEASURED]), minlength=cell_count)
    clamped_flat = np.flatnonzero((flower_hits > 0) | (gap_hits > 0)).astype(np.int32)
    is_ground = codes == _KIND_CODE[GROUND]
    ground_original = np.flatnonzero(is_ground)
    clamped_membership = np.zeros(cell_count, dtype=bool)
    clamped_membership[clamped_flat] = True
    extra_mask = clamped_membership[flat[ground_original]]
    extra_original = ground_original[extra_mask]
    kept_original = ground_original[~extra_mask]
    layer_depth = np.bincount(flat, minlength=final_rows * final_columns).astype(np.int32)
    zone_histogram = np.bincount(zone_codes[extra_original], minlength=len(_ZONE_NAMES)).astype(np.int32)
    zone_counts = {
        _ZONE_NAMES[code]: int(count) for code, count in enumerate(zone_histogram) if count
    }
    penalty = int((zone_histogram * _CARE_WEIGHT).sum())
    return {
        "folds": folds,
        "fold_count": len(folds),
        "folded_rows": final_rows,
        "folded_columns": final_columns,
        "clamped_flat": clamped_flat,
        "clamp_count": int(clamped_flat.size),
        "extra_original": extra_original,
        "extra_white_count": int(extra_original.size),
        "kept_original": kept_original,
        "kept_indigo_count": int(kept_original.size),
        "layer_depth": layer_depth,
        "care": {"zones": zone_counts, "visibility_penalty": penalty},
    }


def _original_rc(flat_index, columns):
    return int(flat_index // columns), int(flat_index % columns)


def materialize(pattern, plan):
    """Attach the worker-facing clamp, cell and placement lists to a chosen plan."""
    if "clamps" in plan:
        return plan
    rows, columns = pattern["rows"], pattern["columns"]
    final_columns = plan["folded_columns"]
    positions, _, _ = apply_folds(rows, columns, plan["folds"])
    plan["placement"] = {
        f"{r},{c}": [int(position[0]), int(position[1])]
        for (r, c), position in zip(
            ((cell["row"], cell["column"]) for cell in pattern["cells"]), positions
        )
    }
    plan["clamps"] = sorted(
        (
            {"row": int(index // final_columns), "column": int(index % final_columns),
             "layers": int(plan["layer_depth"][index])}
            for index in plan["clamped_flat"]
        ),
        key=lambda item: (item["row"], item["column"]),
    )
    plan["extra_white_cells"] = sorted(
        ({"row": r, "column": c} for r, c in (_original_rc(index, columns) for index in plan["extra_original"])),
        key=lambda item: (item["row"], item["column"]),
    )
    plan["kept_indigo_cells"] = sorted(
        ({"row": r, "column": c} for r, c in (_original_rc(index, columns) for index in plan["kept_original"])),
        key=lambda item: (item["row"], item["column"]),
    )
    return plan


def _plan_signature(plan):
    return (
        plan["fold_count"],
        tuple((fold["axis"], fold["seam_before"], fold["flipped_side"]) for fold in plan["folds"]),
        tuple((int(index // plan["folded_columns"]), int(index % plan["folded_columns"]))
              for index in plan["clamped_flat"]),
    )


def plan_orders(frame, options):
    """Return the practical (non-dominated) fold-and-clamp orders for a frame."""
    pattern = read_pattern(frame, options)
    codes, zone_codes = _kind_and_zone_arrays(pattern)
    base = np.dstack(np.mgrid[0:pattern["rows"], 0:pattern["columns"]]).reshape(-1, 2).astype(np.int32)
    evaluations = [
        _evaluate_vectorized(pattern, folds, codes, zone_codes, base)
        for folds in _fold_specs(pattern["rows"], pattern["columns"])
    ]
    # Deduplicate identical clamp footprints, keeping the shortest fold route.
    unique = {}
    for plan in evaluations:
        key = plan["clamped_flat"].tobytes()
        current = unique.get(key)
        if current is None or (
            plan["fold_count"], plan["extra_white_count"]
        ) < (current["fold_count"], current["extra_white_count"]):
            unique[key] = plan
    candidates = list(unique.values())
    # Pareto frontier on clamp count and extra-white ground cells only; orders
    # that share the same physical trade collapse to their shortest fold route.
    trade_groups = {}
    for plan in candidates:
        trade = (plan["clamp_count"], plan["extra_white_count"])
        current = trade_groups.get(trade)
        if current is None or (plan["fold_count"], _plan_signature(plan)) < (
            current["fold_count"], _plan_signature(current)
        ):
            trade_groups[trade] = plan
    trades = list(trade_groups.values())
    frontier = []
    for plan in trades:
        dominated = any(
            other is not plan
            and other["clamp_count"] <= plan["clamp_count"]
            and other["extra_white_count"] <= plan["extra_white_count"]
            and (
                other["clamp_count"] < plan["clamp_count"]
                or other["extra_white_count"] < plan["extra_white_count"]
            )
            for other in trades
        )
        if not dominated:
            frontier.append(plan)
    frontier.sort(key=lambda plan: (
        plan["clamp_count"], plan["extra_white_count"],
        -plan["care"]["visibility_penalty"], _plan_signature(plan),
    ))
    for rank, plan in enumerate(frontier, 1):
        plan["frontier_rank"] = rank
        materialize(pattern, plan)
    pattern_cells = {(cell["row"], cell["column"]): cell for cell in pattern["cells"]}
    return pattern, frontier, candidates, pattern_cells


def unfolded_layout(pattern, plan):
    """The opened scarf after dyeing: white where clamped, indigo elsewhere."""
    materialize(pattern, plan)
    placement = {
        tuple(map(int, key.split(","))): tuple(position)
        for key, position in plan["placement"].items()
    }
    clamped_positions = {(clamp["row"], clamp["column"]) for clamp in plan["clamps"]}
    layout = []
    for cell in pattern["cells"]:
        original = (cell["row"], cell["column"])
        outcome = WHITE if placement[original] in clamped_positions else INDIGO
        layout.append({
            "row": cell["row"], "column": cell["column"],
            "kind": cell["kind"], "result": outcome,
            "clamped": outcome == WHITE,
        })
    return layout


def select_order(frame, options, preference="balanced"):
    """Choose the practical order for this batch and assemble its full report."""
    pattern, frontier, _all, _lookup = plan_orders(frame, options)
    if not frontier:
        raise InputError("No legal fold-and-clamp order protects the measured white pattern.")
    if preference == "fewest-clamps":
        chosen = frontier[0]
    elif preference == "fewest-extra-white":
        chosen = min(frontier, key=lambda plan: (
            plan["extra_white_count"], plan["clamp_count"],
            -plan["care"]["visibility_penalty"], _plan_signature(plan),
        ))
    elif preference in ("collar", "knot"):
        # Among the least-clamp frontier plans, keep extra white away from the
        # worn region named by the batch preference.
        least = min(plan["clamp_count"] for plan in frontier)
        pool = [plan for plan in frontier if plan["clamp_count"] == least]
        if preference == "collar":
            chosen = min(pool, key=lambda plan: (
                plan["care"]["zones"].get("top-edge", 0),
                plan["care"]["zones"].get("corner", 0),
                plan["extra_white_count"], -plan["care"]["visibility_penalty"],
                _plan_signature(plan),
            ))
        else:
            chosen = min(pool, key=lambda plan: (
                plan["care"]["zones"].get("corner", 0),
                plan["care"]["zones"].get("bottom-edge", 0),
                plan["extra_white_count"], -plan["care"]["visibility_penalty"],
                _plan_signature(plan),
            ))
    else:
        # Balanced: smallest clamp count, then the placement that hides extra
        # white in the least visible interior / lower regions.
        chosen = frontier[0]
    layout = unfolded_layout(pattern, chosen)
    return pattern, chosen, frontier, layout


def fold_instructions(plan):
    """Worker-facing fold steps expressed in current-stack grid coordinates."""
    steps = []
    for fold in plan["folds"]:
        axis_text = "row seam" if fold["axis"] == "row" else "column seam"
        if fold["flipped_side"] == "before":
            side_text = "the side above the seam" if fold["axis"] == "row" else "the side left of the seam"
        else:
            side_text = "the side below the seam" if fold["axis"] == "row" else "the side right of the seam"
        steps.append(
            f"Fold {fold['fold']}: on the {fold['rows_before']}×{fold['columns_before']} stack, fold along "
            f"{axis_text} {fold['seam_before']} and flip {side_text} ({fold['flipped_span']} cell(s), "
            f"all layers together, onto the other side; the work face is then "
            f"{fold['rows_after']}×{fold['columns_after']}."
        )
    if not steps:
        steps.append("No fold: clamp directly on the original rectangular work face.")
    return steps


def clamp_instructions(plan):
    return [
        f"Place square clamp {index} on folded work-face cell row {clamp['row']}, column {clamp['column']} "
        f"(counted from the current upper-left cell); it presses {clamp['layers']} layer(s)."
        for index, clamp in enumerate(plan["clamps"], 1)
    ]


def order_planes(frame, pattern, plan, layout):
    """Pixel-sized planes of the promised opened scarf and the clamp footprint."""
    main = np.full(frame.shape, np.nan, dtype=np.float32)
    support = np.zeros(frame.shape, dtype=bool)
    selection = np.zeros(frame.shape, dtype=bool)
    step = pattern["cell_px"]
    for cell in layout:
        y, x = cell["row"] * step, cell["column"] * step
        patch = np.s_[y : y + step, x : x + step]
        observed = frame.valid[patch]
        support[patch] = observed
        main[patch][observed] = 1.0 if cell["result"] == WHITE else 0.0
        if cell["clamped"]:
            selection[patch] = observed
    return main, support, selection


def clamp_dye_order(frame, options):
    preference = options.get("wear_preference", "balanced")
    if preference not in ("balanced", "collar", "knot", "fewest-clamps", "fewest-extra-white"):
        raise InputError("Choose a supported wear preference for the dye order.")
    pattern, chosen, frontier, layout = select_order(frame, options, preference)
    ground_total = pattern["counts"][GROUND]
    report = {
        "title": "Folded square-clamp dye order",
        "statistics": {
            "pattern_rows": pattern["rows"],
            "pattern_columns": pattern["columns"],
            "flower_cells": pattern["counts"][FLOWER],
            "indigo_ground_cells": ground_total,
            "unmeasured_cells": pattern["counts"][UNMEASURED],
            "clamp_count": chosen["clamp_count"],
            "extra_white_cells": chosen["extra_white_count"],
            "kept_indigo_cells": chosen["kept_indigo_count"],
            "fold_count": chosen["fold_count"],
            "frontier_orders": len(frontier),
        },
        "pattern_cells": pattern["cells"],
        "missing_original_measurements": pattern["missing_cells"],
        "fold_steps": fold_instructions(chosen),
        "clamp_steps": clamp_instructions(chosen),
        "clamp_positions": chosen["clamps"],
        "extra_white_positions": chosen["extra_white_cells"],
        "kept_indigo_positions": chosen["kept_indigo_cells"],
        "opened_pattern": layout,
        "care_summary": chosen["care"],
        "practical_orders": [_frontier_entry(plan) for plan in frontier],
        "clamp_rescue_steps": rescue_steps(frontier),
        "wear_preference": preference,
        "guidance": {
            "grid": list(frame.shape),
            "orientation": frame.metadata.orientation,
            "cell_px": pattern["cell_px"],
            "white_light_floor": pattern["white_light_floor"],
            "wear_preference": preference,
            "folds": chosen["folds"],
            "clamp_positions": chosen["clamps"],
            "clamp_count": chosen["clamp_count"],
            "extra_white_count": chosen["extra_white_count"],
            "flower_cells": [
                {"row": cell["row"], "column": cell["column"]}
                for cell in pattern["cells"] if cell["kind"] == FLOWER
            ],
            "placement": chosen["placement"],
        },
        "legend": "Every measured flower cell stays white; ground cells under a clamp are the recorded extra whites, all other ground cells are promised indigo.",
    }
    main, support, selection = order_planes(frame, pattern, chosen, layout)
    arrays = {"main": main, "support": support, "selection": selection}
    return report, arrays


def _frontier_entry(plan):
    return {
        "frontier_rank": plan["frontier_rank"],
        "fold_count": plan["fold_count"],
        "clamp_count": plan["clamp_count"],
        "extra_white_count": plan["extra_white_count"],
        "kept_indigo_count": plan["kept_indigo_count"],
        "folded_rows": plan["folded_rows"],
        "folded_columns": plan["folded_columns"],
        "care_zones": plan["care"]["zones"],
        "visibility_penalty": plan["care"]["visibility_penalty"],
        "clamp_positions": plan["clamps"],
        "extra_white_positions": plan["extra_white_cells"],
        "kept_indigo_positions": plan["kept_indigo_cells"],
        "folds": plan["folds"],
    }


def rescue_steps(frontier):
    """Ground cells that each additional-clamp step rescues back to indigo."""
    steps = []
    for index in range(1, len(frontier)):
        cheaper, richer = frontier[index - 1], frontier[index]
        cheaper_white = {(c["row"], c["column"]) for c in cheaper["extra_white_cells"]}
        richer_white = {(c["row"], c["column"]) for c in richer["extra_white_cells"]}
        rescued = sorted(cheaper_white - richer_white)
        steps.append({
            "from_rank": cheaper["frontier_rank"],
            "to_rank": richer["frontier_rank"],
            "added_clamps": richer["clamp_count"] - cheaper["clamp_count"],
            "rescued_ground_cells": [{"row": r, "column": c} for r, c in rescued],
            "rescued_count": len(rescued),
        })
    return steps


def clamp_dye_repeat(first, second, options):
    """Check the actual opened scarf on the rework bench against a saved order."""
    same_grid(first, second)
    guide = options.get("clamp_finding")
    if not guide:
        raise InputError("Choose the saved folded clamp dye order to repeat.")
    if guide.get("grid") != list(second.shape) or guide.get("orientation") != second.metadata.orientation:
        raise InputError("Measure the repeat on the same original fabric stock grid.")
    cell_px = integer(guide.get("cell_px", 8), "Saved cell width", 3, 120)
    floor = value_range(guide.get("white_light_floor", 65.0), "Saved white lightness floor", 0.0, 100.0)
    repeat_options = dict(options)
    repeat_options["cell_px"] = cell_px
    repeat_options["white_light_floor"] = floor
    pattern = read_pattern(second, repeat_options)
    placement = {}
    for key, position in guide.get("placement", {}).items():
        r, c = map(int, key.split(","))
        placement[(r, c)] = tuple(position)
    clamped = {(item["row"], item["column"]) for item in guide.get("clamp_positions", [])}
    saved_flowers = {
        (int(item["row"]), int(item["column"])) for item in guide.get("flower_cells", [])
    }
    rack_count_raw = options.get("rack_clamp_count")
    rack_count = integer(rack_count_raw, "Clamps counted on the teardown rack", 0, 100000) if rack_count_raw is not None else None
    rows = []
    wrong = []
    missing = []
    flower_failures = []
    blue_promise_failures = []
    for cell in pattern["cells"]:
        original = (cell["row"], cell["column"])
        promised_white = placement[original] in clamped
        promised = WHITE if promised_white else INDIGO
        is_saved_flower = original in saved_flowers
        if cell["kind"] == UNMEASURED:
            observed = "unmeasured"
            acceptable = False
            missing.append({"row": cell["row"], "column": cell["column"]})
        else:
            observed = WHITE if cell["kind"] == FLOWER else INDIGO
            if is_saved_flower:
                # Every original flower must come out white on the opened scarf,
                # even when the repeat capture itself classifies the cell by lightness.
                acceptable = observed == WHITE
                if not acceptable:
                    flower_failures.append(original)
            elif promised == INDIGO:
                # Ground cells that were promised indigo must still be indigo.
                acceptable = observed == INDIGO
                if not acceptable:
                    blue_promise_failures.append(original)
            else:
                # A signed extra-white ground cell was dark on the original
                # draft; the finished scarf cannot be judged from that draft
                # colour, so the clamp plan itself is the only check here.
                acceptable = True
        if not acceptable and cell["kind"] != UNMEASURED:
            wrong.append({
                "row": cell["row"], "column": cell["column"],
                "original_kind": "flower" if is_saved_flower else cell["kind"],
                "promised": promised, "observed": observed,
                "median_lightness": cell["median_lightness"],
            })
        rows.append({
            "row": cell["row"], "column": cell["column"],
            "original_kind": "flower" if is_saved_flower else cell["kind"],
            "promised": promised, "observed": observed,
            "acceptable": acceptable,
            "median_lightness": cell["median_lightness"],
        })
    signed_clamps = int(guide.get("clamp_count", len(clamped)))
    signed_extra = int(guide.get("extra_white_count", -1))
    actual_extra = sum(
        1 for cell in pattern["cells"]
        if cell["kind"] == GROUND and placement[(cell["row"], cell["column"])] in clamped
    )
    over_clamps = rack_count is not None and rack_count > signed_clamps
    over_extra = actual_extra > signed_extra
    usable = not wrong and not missing and not over_clamps and not over_extra
    reasons = []
    if missing:
        reasons.append("Some promised cells have no original measurement on the repeat capture.")
    if flower_failures:
        reasons.append("At least one original flower cell is not white on the opened scarf.")
    if blue_promise_failures:
        reasons.append("At least one ground cell promised indigo has come out white.")
    if over_clamps:
        reasons.append("The teardown rack counted more clamps than the signed order allows.")
    if over_extra:
        reasons.append("The opened scarf shows more extra-white ground cells than the signed order allows.")
    if not reasons:
        reasons.append("Every flower is white, every indigo-promised ground cell is still blue, and the signed clamp and extra-white limits are respected.")
    report = {
        "title": "Folded clamp dye repeat check",
        "statistics": {
            "checked_cells": len(rows),
            "unmeasured_cells": len(missing),
            "dyed_wrong_cells": len(wrong),
            "flower_failures": len(flower_failures),
            "indigo_promise_failures": len(blue_promise_failures),
            "signed_clamp_count": signed_clamps,
            "rack_clamp_count": rack_count,
            "signed_extra_white_cells": signed_extra,
            "actual_extra_white_cells": actual_extra,
            "kept_indigo_cells": sum(
                1 for item in rows
                if item["original_kind"] == GROUND and item["promised"] == INDIGO and item["observed"] == INDIGO
            ),
        },
        "cell_checks": rows,
        "missing_original_measurements": missing,
        "dyed_wrong_cells": wrong,
        "decision": {
            "usable": usable,
            "reason": " ".join(reasons),
            "rack_clamp_count_over": over_clamps,
            "extra_white_over": over_extra,
        },
        "legend": "Repeats the saved fold order on the actual opened scarf: every flower must stay white and ground cells promised indigo must stay blue, within the signed clamp and extra-white limits.",
    }
    main = np.full(second.shape, np.nan, dtype=np.float32)
    support = np.zeros(second.shape, dtype=bool)
    selection = np.zeros(second.shape, dtype=bool)
    step = cell_px
    for item in rows:
        y, x = item["row"] * step, item["column"] * step
        patch = np.s_[y : y + step, x : x + step]
        observed_mask = second.valid[patch]
        support[patch] = observed_mask
        if item["observed"] != "unmeasured":
            main[patch][observed_mask] = 1.0 if item["observed"] == WHITE else 0.0
        if not item["acceptable"]:
            selection[patch] = observed_mask
    arrays = {"main": main, "support": support, "selection": selection}
    return report, arrays

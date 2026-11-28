"""Native calibrated fabric-frame stops and independently acquired bridge scales."""
from collections.abc import Mapping

import numpy as np

from .colour import luminance_from_frame
from .cover import share
from .spatial import rectangle
from .values import InputError, integer, mapping, sequence, text_value


CORNERS = ("A", "B", "C", "D")
STOP_GAUGES = tuple(f"{corner}_{side}" for corner in CORNERS for side in ("low", "high"))
BRIDGE_GAUGES = ("AB", "BC", "CD", "DA")
MOUNT_SETTINGS = {"spread": "Spread", "protect": "Weave protection"}
SETTING_ALIASES = {
    "spread": "spread", "expanded": "spread", "expansion": "spread",
    "展幅": "spread", "展幅档": "spread",
    "protect": "protect", "protected": "protect", "protection": "protect",
    "weave protection": "protect", "weave-protection": "protect",
    "护纹": "protect", "护纹档": "protect",
}
TRIM_KEYS = ("trim_limit", "trim_stop", "protective_limit", "protective_trim_limit", "饰边限位")
CANDIDATE_LIMIT = 256


def box_for(frame, options):
    height, width = frame.shape
    bounds = options.get("points") or [[width * .17, height * .18], [width * .83, height * .82]]
    ys, xs = rectangle(bounds, frame.shape)
    return [int(xs.start), int(ys.start), int(xs.stop) - 1, int(ys.stop) - 1]


def box_members(shape, bounds):
    left, top, right, bottom = bounds
    mask = np.zeros(shape, dtype=bool)
    mask[top:bottom + 1, left:right + 1] = True
    return mask, [[left, top], [right, top], [right, bottom], [left, bottom]]


def checked_box(frame, raw):
    left,top,right,bottom=sequence(raw,"Saved detector bounds",4,4)
    height,width=frame.shape
    left=integer(left,"Original left",0,width-1)
    top=integer(top,"Original top",0,height-1)
    right=integer(right,"Original right",left,width-1)
    bottom=integer(bottom,"Original bottom",top,height-1)
    return [left,top,right,bottom]


def same_grid(current, reference):
    if current.shape!=reference.shape or current.metadata.orientation!=reference.metadata.orientation:
        raise InputError("Use the same receipt detector raster and orientation.")
    if abs(current.metadata.mm_per_pixel/reference.metadata.mm_per_pixel-1)>.005:
        raise InputError("Use the same calibrated receipt spacing in both captures.")


def scope_planes(frame,bounds):
    scope,outline=box_members(frame.shape,bounds)
    light,valid=luminance_from_frame(frame)
    return scope,outline,light,scope&valid


def coverage(scope,observed):
    return {"window_pixels":int(scope.sum()),"observed_pixels":int(observed.sum()),
            "original_coverage":share(observed.sum(),scope.sum())}


def native_pixel(frame,light,x,y):
    valid=bool(frame.valid[y,x])
    return {"x":x,"y":y,"original":valid,"rgb":frame.rgb[y,x].astype(int).tolist() if valid else None,
            "linear_light":float(light[y,x]) if valid else None}


def separation(pixel,channel,minimum):
    color=pixel["rgb"]
    if color is None:
        return None
    return color[channel]-max(v for idx,v in enumerate(color) if idx!=channel)>=minimum


def gauge_rows(bounds,names,provided=None):
    left,top,right,bottom=bounds
    span=bottom-top
    defaults={site:round(top+span*(i+1)/(len(names)+2)) for i,site in enumerate(names)}
    values=mapping(provided or defaults,"Original named gauge rows")
    if set(values)!=set(names):
        raise InputError("Complete all original named gauge rows.")
    rows={name:integer(values[name],"Original gauge row",top,bottom) for name in names}
    if len(set(rows.values()))!=len(rows):
        raise InputError("Record the gauge readings on separate rows.")
    return rows


def scale_options(bounds, options):
    left,top,right,bottom=bounds
    zero=integer(options.get("gauge_zero_x",round(left+(right-left)*.26)),"Original scale zero",left,right)
    step=integer(options.get("pixels_per_tick",2),"Pixel spacing per displacement tick",1,120)
    ticks=integer(options.get("last_tick",7),"Last calibrated displacement tick",1,40)
    if zero+ticks*step>right:
        raise InputError("Keep the full calibrated scale inside the original mark.")
    gap=integer(options.get("gauge_green_gap",60),"Original green marker separation",1,240)
    return zero,step,ticks,gap


def read_gauges(frame,light,rows,scale):
    zero,step,ticks,minimum=scale
    output={}
    for site,y in rows.items():
        measured=[]
        for amount in range(ticks+1):
            marker=native_pixel(frame,light,zero+step*amount,y)
            measured.append({**marker,"tick":amount,"active":separation(marker,1,minimum)})
        supported=[row for row in measured if row["active"] is True]
        selected=supported[0] if len(supported)==1 else None
        output[site]={"value":selected["tick"] if selected else None,"marker":selected,"original_ticks":measured}
    return output


def ticks_from(fields):
    return {name: row["value"] for name, row in fields.items()}


def marker_plane(frame, fields):
    selection = np.zeros(frame.shape, dtype=bool)
    for row in fields.values():
        if row["marker"] is not None:
            point = row["marker"]
            selection[point["y"], point["x"]] = True
    return selection


def measure_planes(frame, scope, measured, light, fields):
    return {
        "main": np.where(measured, light, np.nan),
        "support": measured,
        "selection": marker_plane(frame, fields),
        "uncertain": scope & ~measured,
    }


def calibrated_text(bounds, rows, scale):
    return {
        "bounds_xyxy": bounds,
        "bridge_rows": rows,
        **dict(zip(("gauge_zero_x", "pixels_per_tick", "last_tick", "gauge_green_gap"), scale)),
    }




def stop_limits(corner_stops):
    """Return the walkable integer tick range for every corner from a saved ledger."""
    limits = {}
    for corner in CORNERS:
        entry = corner_stops.get(corner) if isinstance(corner_stops, Mapping) else None
        if not isinstance(entry, Mapping):
            raise InputError(f"Record the original stop limit for clamp {corner}.")
        low, high = entry.get("lower"), entry.get("upper")
        if low is None or high is None:
            raise InputError(f"Clamp {corner} lacks an original stop limit at one of its marks.")
        low = integer(low, f"Clamp {corner} lower stop", 0, 1000)
        high = integer(high, f"Clamp {corner} upper stop", 0, 1000)
        if high < low:
            raise InputError(f"Clamp {corner} upper stop lies below its lower stop.")
        limits[corner] = (low, high)
    return limits


def original_centres(stops, limits):
    """Only a clamp read at exactly one tick has a known original position."""
    centres = {}
    for corner in CORNERS:
        entry = stops[corner]
        low, high = limits[corner]
        if isinstance(entry, Mapping) and entry.get("lower") is not None and entry.get("lower") == entry.get("upper"):
            centres[corner] = integer(entry["lower"], f"Clamp {corner} original position", low, high)
    return centres


def opening_for(positions, limits):
    """Usable opening is the narrower of the two upper and the two lower span widths."""
    if set(positions) != set(CORNERS) or not all(
        isinstance(positions[key], int) and not isinstance(positions[key], bool) for key in CORNERS
    ):
        raise InputError("Mount positions must give one whole tick for each clamp A, B, C and D.")
    for corner in CORNERS:
        low, high = limits[corner]
        if not low <= positions[corner] <= high:
            raise InputError(f"Clamp {corner} must remain inside its original stop limit {low}–{high}.")
    return min(positions["B"] - positions["A"], positions["C"] - positions["D"])


def mount_setting(options):
    raw = options.get("mount_setting", options.get("mode", "spread"))
    if not isinstance(raw, str):
        raise InputError("Choose the spread or weave-protection mounting setting.")
    setting = SETTING_ALIASES.get(raw.strip().lower().replace("_", " "))
    if setting is None:
        raise InputError("Choose the spread or weave-protection mounting setting.")
    return setting


def protect_ceiling(options, limits, setting):
    """Weave protection holds clamp B at the trim limit supplied with this mount.

    A trim limit beyond B's original stop limit is capped there; below it, no mount exists.
    """
    if setting != "protect":
        return None
    raw = next((options[key] for key in TRIM_KEYS
                if options.get(key) is not None and options.get(key) != ""), None)
    if raw is None:
        raise InputError("Enter the protective trim limit for clamp B.")
    trim = integer(raw, "Protective trim limit for clamp B", 0, 1000)
    low, high = limits["B"]
    if trim < low:
        raise InputError(f"The trim limit for clamp B lies below its original stop limit {low}–{high}.")
    return min(trim, high)


def corner_pairs(limits):
    """Left-to-right tick pairs for the upper (A,B) and lower (D,C) clamp edges."""
    top = [(a, b) for a in range(limits["A"][0], limits["A"][1] + 1)
           for b in range(limits["B"][0], limits["B"][1] + 1) if b >= a]
    bottom = [(d, c) for c in range(limits["C"][0], limits["C"][1] + 1)
              for d in range(limits["D"][0], limits["D"][1] + 1) if c >= d]
    return top, bottom


def widest_pair(pairs):
    width, pair = max(((pair[1] - pair[0], pair) for pair in pairs),
                      key=lambda item: (item[0], -item[1][0], -item[1][1]), default=(None, None))
    return pair, width


def mount_candidates(stops, options):
    """Take the widest usable opening the selected mounting setting allows."""
    setting = mount_setting(options)
    try:
        limits = stop_limits(stops)
    except InputError as error:
        return {
            "available": False, "setting": setting, "setting_label": MOUNT_SETTINGS[setting],
            "limits": None, "trim_limit": None, "original_centres": {}, "opening": None,
            "positions": None, "reachable": [], "reason": str(error),
        }
    ceiling = protect_ceiling(options, limits, setting)
    original = original_centres(stops, limits)
    top, bottom = corner_pairs(limits)
    if ceiling is not None:
        top = [(a, b) for a, b in top if b == ceiling]
    top_pair, top_width = widest_pair(top)
    bottom_pair, bottom_width = widest_pair(bottom)
    available = top_pair is not None and bottom_pair is not None
    opening = min(top_width, bottom_width) if available else None
    plan = {
        "available": available and opening is not None and opening >= 0,
        "setting": setting,
        "setting_label": MOUNT_SETTINGS[setting],
        "limits": {key: list(value) for key, value in limits.items()},
        "trim_limit": ceiling,
        "original_centres": original,
        "opening": opening,
        "positions": None,
        "reachable": [],
        "reason": None,
    }
    if top_pair is None or bottom_pair is None:
        plan["reason"] = (
            "Clamp B cannot sit at the protective trim limit, so no usable opening exists."
            if ceiling is not None else "The original stop limits leave no left-to-right opening."
        )
        return plan
    if opening < 0:
        plan["reason"] = "The clamps would cross, so no usable opening exists."
        return plan
    plan["positions"] = {"A": top_pair[0], "B": top_pair[1], "C": bottom_pair[1], "D": bottom_pair[0]}
    top = sorted((pair for pair in top if pair[1] - pair[0] >= opening),
                 key=lambda pair: (-(pair[1] - pair[0]), pair[0], pair[1]))
    bottom = sorted((pair for pair in bottom if pair[1] - pair[0] >= opening),
                    key=lambda pair: (-(pair[1] - pair[0]), pair[0], pair[1]))
    plan["reachable"] = [
        {"A": a, "B": b, "C": c, "D": d, "opening": opening}
        for a, b in top for d, c in bottom
    ][:CANDIDATE_LIMIT]
    return plan


def mount_reports(plan):
    """Readable records of each clamp's original position, limit and chosen tick."""
    positions = plan["positions"]
    return [
        {
            "clamp": corner,
            "original": plan["original_centres"].get(corner),
            "limit_low": plan["limits"][corner][0] if plan["limits"] else None,
            "limit_high": plan["limits"][corner][1] if plan["limits"] else None,
            "chosen": positions[corner] if positions else None,
        }
        for corner in CORNERS
    ]


def bridge_assignments(plan, readings):
    """Clamp groups inside the archived limits that explain every observed bridge scale."""
    limits = plan.get("limits")
    opening = plan.get("opening")
    if not limits or opening is None or opening < 0:
        return None
    ceiling = plan.get("trim_limit")
    found = []
    for a in range(limits["A"][0], limits["A"][1] + 1):
        for b in range(limits["B"][0], limits["B"][1] + 1):
            if b < a or (ceiling is not None and b != ceiling):
                continue
            if readings["AB"] is not None and b - a != readings["AB"]:
                continue
            for c in range(limits["C"][0], limits["C"][1] + 1):
                if readings["BC"] is not None and abs(c - b) != readings["BC"]:
                    continue
                for d in range(limits["D"][0], limits["D"][1] + 1):
                    if c < d:
                        continue
                    if readings["CD"] is not None and c - d != readings["CD"]:
                        continue
                    if readings["DA"] is not None and abs(d - a) != readings["DA"]:
                        continue
                    if min(b - a, c - d) < opening:
                        continue
                    positions = {"A": a, "B": b, "C": c, "D": d}
                    found.append({"positions": positions, "opening": min(b - a, c - d),
                                  "routes": bridge_routes(positions)})
                    if len(found) >= CANDIDATE_LIMIT:
                        return found
    return found


def bridge_routes(positions):
    """Both routes between the same actual clamp positions, from A round to C."""
    upper = {"AB": positions["B"] - positions["A"], "BC": positions["C"] - positions["B"]}
    lower = {"DA": positions["D"] - positions["A"], "CD": positions["C"] - positions["D"]}
    return {
        "A_via_B_to_C": {"steps": upper, "displacement": upper["AB"] + upper["BC"]},
        "A_via_D_to_C": {"steps": lower, "displacement": lower["DA"] + lower["CD"]},
        "agrees": upper["AB"] + upper["BC"] == lower["DA"] + lower["CD"],
    }




def archived_centres(guide):
    """Original clamp positions recorded by a ledger saved before mount plans existed."""
    stops = guide.get("corner_stops") if isinstance(guide, Mapping) else None
    if not isinstance(stops, Mapping):
        return {}
    centres = {}
    for corner in CORNERS:
        entry = stops.get(corner)
        if isinstance(entry, Mapping) and entry.get("lower") is not None and entry.get("lower") == entry.get("upper"):
            centres[corner] = entry["lower"]
    return centres


def legacy_mount_plan(guide):
    """Rebuild the archived limits for a register saved before mount plans were recorded."""
    stops = guide.get("corner_stops") if isinstance(guide, Mapping) else None
    try:
        limits = stop_limits(stops)
    except InputError:
        return None
    centres = archived_centres(guide)
    positions = {corner: centres.get(corner) for corner in CORNERS}
    opening = None
    if all(value is not None for value in positions.values()):
        opening = min(positions["B"] - positions["A"], positions["C"] - positions["D"])
    return mount_plan({
        "setting": "spread", "setting_label": "Spread (archived limits)", "trim_limit": None,
        "limits": {key: list(value) for key, value in limits.items()},
        "original_centres": centres, "opening": opening, "positions": positions,
        "available": opening is not None and opening >= 0,
    })


def bridge_verification(plan, readings):
    """Decide whether one clamp group explains all readings at the archived opening."""
    missing = [span for span in BRIDGE_GAUGES if readings.get(span) is None]
    observed = {span: readings.get(span) for span in BRIDGE_GAUGES}
    base = {
        "missing_bridges": missing,
        "observed_count": len(BRIDGE_GAUGES) - len(missing),
        "original_positions": None,
        "archived_positions": None,
        "archived_opening": None,
        "possible_positions": [],
        "possible_count": 0,
    }
    if not isinstance(plan, Mapping) or not plan.get("available") or plan.get("opening") is None:
        return {
            **base, "status": "unavailable", "verified": False,
            "reason": "The saved warp register has no usable opening or original stop limits to check.",
        }
    base["original_positions"] = plan.get("original_centres")
    base["archived_positions"] = plan.get("positions")
    base["archived_opening"] = plan.get("opening")
    found = bridge_assignments(plan, observed)
    if not found:
        reason = "No clamp group inside this setting's limits reproduces the measured bridge scales."
        if missing:
            reason += " The remaining readings exclude every possible mounting."
        return {**base, "status": "mismatch", "verified": False, "reason": reason}
    complete = not missing
    reason = "One clamp group explains every bridge scale at the archived opening."
    if not complete:
        reason = "The measured bridge scales leave possible clamp groups, but some scales were not read."
    return {
        **base,
        "status": "verified" if complete else "pending",
        "verified": complete,
        "possible_positions": found,
        "possible_count": len(found),
        "reason": reason,
    }



def mount_ledger(frame, options):
    """Read the original stop scales and propose clamp positions for the requested setting."""
    bounds = box_for(frame, options)
    scope, outline, light, measured = scope_planes(frame, bounds)
    stop_rows = gauge_rows(bounds, STOP_GAUGES, options.get("stop_rows"))
    bridge_rows = gauge_rows(bounds, BRIDGE_GAUGES, options.get("bridge_rows"))
    scale = scale_options(bounds, options)
    fields = read_gauges(frame, light, stop_rows, scale)
    stop_values = ticks_from(fields)
    native_stops = {}
    for corner in CORNERS:
        lower = stop_values[f"{corner}_low"]
        upper = stop_values[f"{corner}_high"]
        native_stops[corner] = {"lower": lower, "upper": upper}
    plan = mount_candidates(native_stops, options)
    label = text_value(options.get("worksheet_label", "Warp register"), "Register note", 60)
    guide = {
        **calibrated_text(bounds, bridge_rows, scale),
        "worksheet_label": label,
        "grid": list(frame.shape),
        "orientation": frame.metadata.orientation,
        "source_scale_mm": frame.metadata.mm_per_pixel,
        "stop_values": stop_values,
        "corner_stops": native_stops,
        "mount": mount_plan(plan),
    }
    report = {
        "title": "Warp mount ledger",
        "annotation": outline,
        "native_stop_marks": fields,
        "corner_stops": native_stops,
        "clamp_options": mount_reports(plan),
        "statistics": {
            **coverage(scope, measured),
            "measured_original_stops": sum(value is not None for value in stop_values.values()),
            "mounting_setting": plan["setting_label"],
            "usable_opening": plan["opening"],
            "protective_trim_limit": plan["trim_limit"],
            "reachable_mountings": len(plan["reachable"]),
        },
        "guidance": guide,
        "decision": {
            "usable": plan["available"],
            "reason": plan["reason"] or (
                f"{plan['setting_label']} mounting reaches a usable opening of {plan['opening']} tick(s)."
            ),
        },
        "legend": "Reads the observed lower and upper stop marks for each clamp on its own calibrated scale.",
    }
    if plan["positions"]:
        report["selected_mount"] = {"positions": plan["positions"], "opening": plan["opening"]}
    return report, measure_planes(frame, scope, measured, light, fields)


def mount_plan(plan):
    """Archive the chosen setting, limits and opening with the saved ledger."""
    return {
        "setting": plan["setting"],
        "setting_label": plan["setting_label"],
        "trim_limit": plan["trim_limit"],
        "limits": plan["limits"],
        "original_centres": plan["original_centres"],
        "opening": plan["opening"],
        "positions": plan["positions"],
        "available": plan["available"],
    }


def confirm_saved_grid(frame, guide):
    if guide.get("grid") != list(frame.shape) or guide.get("orientation") != frame.metadata.orientation:
        raise InputError("Choose the recorded bridge detector raster and orientation.")
    recorded_spacing = float(guide.get("source_scale_mm", 0))
    if abs(recorded_spacing / frame.metadata.mm_per_pixel - 1) > .005:
        raise InputError("Use the recorded bridge detector spacing.")


def bridge_receipt(frame, options):
    guide = options.get("mount_finding")
    if guide:
        confirm_saved_grid(frame, guide)
    bounds = checked_box(frame, guide["bounds_xyxy"]) if guide else box_for(frame, options)
    config = guide or options
    scope, outline, light, measured = scope_planes(frame, bounds)
    rows = gauge_rows(bounds, BRIDGE_GAUGES, config.get("bridge_rows"))
    fields = read_gauges(frame, light, rows, scale_options(bounds, config))
    readings = ticks_from(fields)
    plan = guide.get("mount") if isinstance(guide, Mapping) else None
    plan = plan if isinstance(plan, Mapping) else legacy_mount_plan(guide)
    verification = bridge_verification(plan, readings)
    reading = [value for value in readings.values() if value is not None]
    report = {
        "title": "Bridge scale receipt",
        "annotation": outline,
        "native_bridges": fields,
        "bridge_reading": [
            {
                "bridge": span,
                "observed_ticks": readings[span],
                "missing": readings[span] is None,
                "original_x": rows[span],
            }
            for span in BRIDGE_GAUGES
        ],
        "statistics": {
            **coverage(scope, measured),
            "observed_bridge_count": len(reading),
            "total_bridge_displacement": sum(reading) if reading else None,
            "mean_bridge_displacement": sum(reading) / len(reading) if reading else None,
            "mounting_setting": (plan or {}).get("setting_label") if isinstance(plan, Mapping) else None,
            "archived_opening": verification["archived_opening"],
            "bridge_agreement": verification["status"],
            "possible_mountings": verification["possible_count"],
        },
        "bridge_check": verification,
        "possible_mounts": [
            {
                "A": item["positions"]["A"], "B": item["positions"]["B"],
                "C": item["positions"]["C"], "D": item["positions"]["D"],
                "opening": item["opening"],
                "A_via_B_to_C": item["routes"]["A_via_B_to_C"]["displacement"],
                "A_via_D_to_C": item["routes"]["A_via_D_to_C"]["displacement"],
                "routes_agree": item["routes"]["agrees"],
            }
            for item in verification["possible_positions"]
        ],
        "decision": {
            "usable": verification["verified"],
            "reason": verification["reason"],
        },
        "legend": "Reads each independent bridge scale as an unsigned displacement on the original detector.",
    }
    return report, measure_planes(frame, scope, measured, light, fields)


def native_gauge_row(frame, options):
    bounds = box_for(frame, options)
    left, top, right, bottom = bounds
    y = integer(options.get("row", (top + bottom) // 2), "Original scale row", top, bottom)
    scope, outline, light, measured = scope_planes(frame, [left, y, right, y])
    return {
        "title": "Native woven scale row",
        "annotation": outline,
        "statistics": coverage(scope, measured),
        "profile": [native_pixel(frame, light, x, y) for x in range(left, right + 1)],
        "legend": "Shows native scale ticks and their actual acquisition support.",
    }, {
        "main": np.where(measured, light, np.nan),
        "support": measured,
        "selection": measured,
        "uncertain": scope & ~measured,
    }

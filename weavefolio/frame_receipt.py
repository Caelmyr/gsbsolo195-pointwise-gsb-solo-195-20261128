"""Native calibrated fabric-frame stops and independently acquired bridge scales."""
import numpy as np

from .colour import luminance_from_frame
from .cover import share
from .spatial import rectangle
from .values import InputError, integer, mapping, sequence, text_value


CORNERS = ("A", "B", "C", "D")
STOP_GAUGES = tuple(f"{corner}_{side}" for corner in CORNERS for side in ("low", "high"))
BRIDGE_GAUGES = ("AB", "BC", "CD", "DA")


def box_for(frame, options):
    height, width = frame.shape
    bounds = options.get("points") or [[width * .17, height * .18], [width * .83, height * .82]]
    ys, xs = rectangle(bounds, frame.shape)
    return [int(xs.start), int(ys.start), int(xs.stop) - 1, int(ys.stop) - 1]


def box_members(shape, bounds):
    left, top, right, bottom = bounds
    mask=np.zeros(shape,dtype=bool)
    mask[top:bottom+1,left:right+1]=True
    return mask,[[left,top],[right,top],[right,bottom],[left,bottom]]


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


def mount_ledger(frame, options):
    """Find visible mechanical stop marks, keeping the optical readings separate."""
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
    label = text_value(options.get("worksheet_label", "Warp register"), "Register note", 60)
    guide = {
        **calibrated_text(bounds, bridge_rows, scale),
        "worksheet_label": label,
        "grid": list(frame.shape),
        "orientation": frame.metadata.orientation,
        "source_scale_mm": frame.metadata.mm_per_pixel,
        "stop_values": stop_values,
        "corner_stops": native_stops,
    }
    report = {
        "title": "Warp mount ledger",
        "annotation": outline,
        "native_stop_marks": fields,
        "corner_stops": native_stops,
        "statistics": {
            **coverage(scope, measured),
            "measured_original_stops": sum(value is not None for value in stop_values.values()),
        },
        "guidance": guide,
        "legend": "Reads the observed lower and upper stop marks for each clamp on its own calibrated scale.",
    }
    return report, measure_planes(frame, scope, measured, light, fields)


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
    reading = [value for value in ticks_from(fields).values() if value is not None]
    report = {
        "title": "Bridge scale receipt",
        "annotation": outline,
        "native_bridges": fields,
        "statistics": {
            **coverage(scope, measured),
            "observed_bridge_count": len(reading),
            "total_bridge_displacement": sum(reading) if reading else None,
            "mean_bridge_displacement": sum(reading) / len(reading) if reading else None,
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

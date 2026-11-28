"""Shift handover spot sheet: fixed-scale native weave plates with exact replay.

The handover is built from saved point observations ("spots"). Every printed
position is one contiguous solid read of the original detector grid at a single
native scale. Detector gaps and annotations are never printed as weave: a tile
that cannot carry a full preferred window keeps its smaller solid read centred
on a visibly blank mat instead of inventing pixels.

A spot is only considered handed over when its centre keeps a complete solid
square window of at least ``MIN_WINDOW``. A complete ``FULL_WINDOW`` (11x11)
square is the preferred full texture that lets the next shift relocate the
original marking. Several spots may share a plate position only when they read
the identical source patch.
"""

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .colour import inspect_point
from .render import png_bytes
from .values import InputError


GRID_SIDE = 15
PLATE_COUNT = 2
PLATE_CAPACITY = GRID_SIDE * GRID_SIDE
TOTAL_CAPACITY = PLATE_COUNT * PLATE_CAPACITY
FULL_WINDOW = 11
MIN_WINDOW = 3
NATIVE_SCALE = 4
CELL = FULL_WINDOW * NATIVE_SCALE + 18
GAP = 10
MARGIN = 30
TILE_SIZE = FULL_WINDOW * NATIVE_SCALE

# Handover classification, persisted verbatim in the machine-readable manifest.
FULL_TEXTURE = "full_texture"
PARTIAL_TEXTURE = "partial_texture"
DEFERRED = "deferred"
TRUE_MISSING = "true_missing"
RESERVED = "reserved"

CATEGORIES = (FULL_TEXTURE, PARTIAL_TEXTURE, DEFERRED, TRUE_MISSING)
CATEGORY_BORDER = {
    FULL_TEXTURE: (47, 110, 81),
    PARTIAL_TEXTURE: (168, 112, 31),
    RESERVED: (190, 196, 186),
}
CATEGORY_LABEL = {
    FULL_TEXTURE: "Full 11x11 original texture delivered",
    PARTIAL_TEXTURE: "Solid centre read delivered (<11x11); blank mat is non-weave",
    DEFERRED: "Valid centre, but no complete 3x3 read - held for the next sheet",
    TRUE_MISSING: "Centre has no measured support - genuine gap, not a weave read",
}
SELECTION_POLICY = (
    "Spots are taken in their saved order. Full 11x11 patches are placed first and "
    "spots reading the identical patch share one plate position; solid smaller reads "
    "then each take one position. Positions fill plate A then plate B. A spot that "
    "cannot keep a complete 3x3 solid square, or whose centre is unsupported, occupies "
    "no position and is reported as deferred or true missing."
)

REPLAY_FIELDS = (
    "x", "y", "aperture_radius", "valid", "requested",
    "centre_rgb", "median_rgb", "median_lab", "mad_lab",
)


def largest_centered_window(frame, x, y):
    """Largest fully supported odd square side centred on the pixel.

    Returns 0 when the centre pixel itself is outside the recorded support, so a
    genuine gap is never confused with a thin-but-real read.
    """
    height, width = frame.shape
    if not frame.valid[y, x]:
        return 0
    edge_limit = 2 * min(x, y, width - 1 - x, height - 1 - y) + 1
    side = min(FULL_WINDOW, edge_limit)
    while side >= MIN_WINDOW:
        half = side // 2
        if bool(frame.valid[y - half:y + half + 1, x - half:x + half + 1].all()):
            return side
        side -= 2
    return 1


def centered_box(frame, x, y, side):
    half = side // 2
    height, width = frame.shape
    left = max(0, x - half)
    top = max(0, y - half)
    right = min(width, x + half + 1)
    bottom = min(height, y + half + 1)
    return left, top, right, bottom


def classify(window):
    if window <= 0:
        return TRUE_MISSING
    if window >= FULL_WINDOW:
        return FULL_TEXTURE
    if window >= MIN_WINDOW:
        return PARTIAL_TEXTURE
    return DEFERRED


def replay_spots(frame, items):
    """Independently re-read every saved point and compare with its stored read."""
    replayed = []
    for entry in items:
        baseline = entry["observed"]
        check = inspect_point(frame, baseline["x"], baseline["y"], baseline["aperture_radius"])
        matched = all(check[k] == baseline[k] for k in REPLAY_FIELDS)
        replayed.append({
            "id": entry["id"], "title": entry["title"], "matches": matched,
            "observed_pixels": check["valid"], "source_colour": check["median_rgb"],
            "re_read": check,
        })
    return {"observations": replayed, "all_match": all(x["matches"] for x in replayed)}


def _reason(category, window):
    if category == TRUE_MISSING:
        return "Centre pixel has no measured support; recorded as a genuine gap."
    if category == DEFERRED:
        if window > 1:
            return (f"Largest complete solid square at the centre is {window}x{window}; a complete "
                    f"{MIN_WINDOW}x{MIN_WINDOW} original read cannot be guaranteed.")
        return f"No complete {MIN_WINDOW}x{MIN_WINDOW} solid square at the centre."
    if category == PARTIAL_TEXTURE:
        return (f"Only a {window}x{window} complete solid square is available; the rest of the "
                "11x11 position is blank mat and is not original weave.")
    return f"Complete {FULL_WINDOW}x{FULL_WINDOW} original texture around the centre."


def build_handoff(frame, spots):
    """Decide what each spot delivers and assign plate positions deterministically."""
    if not spots:
        raise InputError("Save at least one observed image point to produce a handover sheet.")

    replay = {row["id"]: row for row in replay_spots(frame, spots)["observations"]}
    spot_rows = []
    full_groups = {}
    partial_rows = []
    for order, spot in enumerate(spots):
        x, y = int(spot["x"]), int(spot["y"])
        window = largest_centered_window(frame, x, y)
        category = classify(window)
        record = {
            "order": order, "id": spot["id"], "title": spot["title"], "x": x, "y": y,
            "window": int(window), "category": category, "slot": None,
            "reason": _reason(category, window),
            "observed": spot["observed"], "re_read": replay[spot["id"]]["re_read"],
            "replay_matches": replay[spot["id"]]["matches"],
        }
        spot_rows.append(record)
        if category == FULL_TEXTURE:
            box = centered_box(frame, x, y, FULL_WINDOW)
            full_groups.setdefault(box, []).append(record)
        elif category == PARTIAL_TEXTURE:
            partial_rows.append(record)

    slots = []

    def place(category, box, window, records):
        index = len(slots)
        if index >= TOTAL_CAPACITY:
            for record in records:
                record["category"] = DEFERRED
                record["slot"] = None
                record["reason"] = (
                    f"Both {GRID_SIDE}x{GRID_SIDE} plates are full ({TOTAL_CAPACITY} positions); "
                    "held for the next sheet."
                )
            return
        plate, row, column = slot_position(index)
        slot = {
            "index": index, "plate": plate, "row": row, "column": column,
            "code": f"{plate}{row + 1:02d}{column + 1:02d}",
            "category": category, "source_box": list(box), "window": int(window),
            "spot_ids": [record["id"] for record in records],
            "spot_titles": [record["title"] for record in records],
        }
        slots.append(slot)
        for record in records:
            record["slot"] = slot["code"]

    for box, records in sorted(full_groups.items(),
                               key=lambda item: min(r["order"] for r in item[1])):
        place(FULL_TEXTURE, box, FULL_WINDOW, records)
    for record in partial_rows:
        box = centered_box(frame, record["x"], record["y"], record["window"])
        place(PARTIAL_TEXTURE, box, record["window"], [record])

    counts = {name: sum(1 for row in spot_rows if row["category"] == name)
              for name in CATEGORIES}
    delivered = counts[FULL_TEXTURE] + counts[PARTIAL_TEXTURE]
    return {
        "title": "Shift handover spot sheet",
        "capture": frame.metadata.name,
        "frame": {"width": int(frame.shape[1]), "height": int(frame.shape[0]),
                  "mm_per_pixel": frame.metadata.mm_per_pixel},
        "plate_layout": {"plates": PLATE_COUNT, "rows": GRID_SIDE, "columns": GRID_SIDE,
                         "positions_per_plate": PLATE_CAPACITY, "total_positions": TOTAL_CAPACITY},
        "windows": {"preferred_full": FULL_WINDOW, "minimum_handover": MIN_WINDOW,
                    "native_scale_per_printed_pixel": NATIVE_SCALE},
        "selection_policy": SELECTION_POLICY,
        "counts": {**counts, "delivered": delivered,
                   "positions_used": len(slots), "positions_free": TOTAL_CAPACITY - len(slots),
                   "replay_all_match": all(row["replay_matches"] for row in spot_rows)},
        "slots": slots,
        "spots": [
            {
                "id": row["id"], "title": row["title"], "pixel": [row["x"], row["y"]],
                "category": row["category"], "complete_window": row["window"],
                "slot": row["slot"], "reason": row["reason"],
                "replay_matches": row["replay_matches"],
                "original_reading": row["observed"], "re_reading": row["re_read"],
            }
            for row in spot_rows
        ],
    }


def slot_position(index):
    plate = "A" if index < PLATE_CAPACITY else "B"
    local = index % PLATE_CAPACITY
    return plate, local // GRID_SIDE, local % GRID_SIDE


def _mat_tile(size):
    tile = np.zeros((size, size, 3), dtype=np.uint8)
    y, x = np.indices((size, size))
    dark = ((x // 6 + y // 6) % 2) != 0
    tile[dark] = (63, 70, 74)
    tile[~dark] = (40, 46, 52)
    return tile


def _fit_text(draw, text, font, max_width):
    text = str(text)
    if draw.textlength(text, font=font) <= max_width:
        return text
    ellipsis = "..."
    while text and draw.textlength(text + ellipsis, font=font) > max_width:
        text = text[:-1]
    return (text + ellipsis) if text else ellipsis


def _notches(draw, left, top, size, colour):
    half = size // 2
    length = max(4, size // 10)
    pen = max(2, NATIVE_SCALE // 2)
    for nx, ny, horizontal in (
        (left + half, top, True), (left + half, top + size - pen, True),
        (left, top + half, False), (left + size - pen, top + half, False),
    ):
        if horizontal:
            draw.rectangle([nx - length // 2, ny, nx + length // 2, ny + pen - 1], fill=colour)
        else:
            draw.rectangle([nx, ny - length // 2, nx + pen - 1, ny + length // 2], fill=colour)


def _header(draw, width, frame, counts):
    title_font = ImageFont.load_default(size=24)
    head_font = ImageFont.load_default(size=15)
    soft_font = ImageFont.load_default(size=13)
    draw.text((MARGIN, 18), "SHIFT HANDOVER SPOT SHEET", fill=(22, 38, 34), font=title_font)
    draw.text((MARGIN, 52), _fit_text(draw, frame.metadata.name, head_font, width - 2 * MARGIN),
              fill=(48, 66, 60), font=head_font)
    total_spots = sum(counts[name] for name in CATEGORIES)
    summary = (
        f"{counts['delivered']} of {total_spots} spots delivered  ·  "
        f"{counts[FULL_TEXTURE]} full 11x11  ·  {counts[PARTIAL_TEXTURE]} partial  ·  "
        f"{counts[DEFERRED]} deferred  ·  {counts[TRUE_MISSING]} true missing  ·  "
        f"{counts['positions_used']}/{TOTAL_CAPACITY} print positions used"
    )
    draw.text((MARGIN, 76), summary, fill=(48, 66, 60), font=soft_font)
    note = (f"Native scale {NATIVE_SCALE}:1 nearest-neighbour  ·  {frame.metadata.mm_per_pixel:g} "
            "mm per detector pixel  ·  blank mat and dark cells are non-weave gaps, never original texture")
    draw.text((MARGIN, 96), _fit_text(draw, note, soft_font, width - 2 * MARGIN),
              fill=(96, 104, 96), font=soft_font)
    draw.line((MARGIN, 118, width - MARGIN, 118), fill=(190, 196, 186), width=2)
    return 134


def _legend(draw, width, top):
    font = ImageFont.load_default(size=13)
    column_gap = 30
    column_width = (width - 2 * MARGIN - column_gap) // 2
    for index, category in enumerate((FULL_TEXTURE, PARTIAL_TEXTURE, DEFERRED, TRUE_MISSING)):
        x = MARGIN + (index % 2) * (column_width + column_gap)
        row_y = top + (index // 2) * 26
        colour = CATEGORY_BORDER.get(category, (120, 120, 120))
        draw.rectangle([x, row_y, x + 16, row_y + 16], outline=colour, width=3)
        draw.text((x + 22, row_y + 1),
                  _fit_text(draw, CATEGORY_LABEL[category], font, column_width - 22),
                  fill=(48, 66, 60), font=font)
    note_y = top + 2 * 26 + 4
    draw.text((MARGIN, note_y),
              "Centre ticks sit on the tile border only; nothing is drawn over the original weave.",
              fill=(96, 104, 96), font=font)
    return note_y + 24


def _draw_plate(img, draw, frame, manifest, plate_letter, top):
    width = img.width
    plate_width = GRID_SIDE * CELL + (GRID_SIDE - 1) * GAP
    left0 = (width - plate_width) // 2
    title_font = ImageFont.load_default(size=18)
    font = ImageFont.load_default(size=11)
    draw.text((left0, top), f"Plate {plate_letter} · {GRID_SIDE}x{GRID_SIDE} equal print positions",
              fill=(22, 38, 34), font=title_font)
    grid_top = top + 30
    slots = {slot["index"]: slot for slot in manifest["slots"] if slot["plate"] == plate_letter}
    for row in range(GRID_SIDE):
        for column in range(GRID_SIDE):
            index = (0 if plate_letter == "A" else PLATE_CAPACITY) + row * GRID_SIDE + column
            cell_left = left0 + column * (CELL + GAP)
            cell_top = grid_top + row * (CELL + GAP)
            slot = slots.get(index)
            if slot is None:
                tile = _mat_tile(TILE_SIZE)
                border = CATEGORY_BORDER[RESERVED]
                code = f"{plate_letter}{row + 1:02d}{column + 1:02d}"
                caption = "RESERVED"
                window = FULL_WINDOW
            else:
                box = slot["source_box"]
                native = frame.rgb[box[1]:box[3], box[0]:box[2]]
                content = Image.fromarray(native).resize(
                    (native.shape[1] * NATIVE_SCALE, native.shape[0] * NATIVE_SCALE),
                    Image.Resampling.NEAREST,
                )
                tile = _mat_tile(TILE_SIZE)
                paste = (TILE_SIZE - content.width) // 2
                tile[paste:paste + content.height, paste:paste + content.width] = np.asarray(content)
                border = CATEGORY_BORDER[slot["category"]]
                code = slot["code"]
                caption = ",".join(slot["spot_titles"])
                window = slot["window"]
            img.paste(Image.fromarray(tile), (cell_left, cell_top))
            draw.rectangle([cell_left, cell_top, cell_left + TILE_SIZE - 1,
                            cell_top + TILE_SIZE - 1], outline=border, width=2)
            _notches(draw, cell_left, cell_top, TILE_SIZE, (250, 226, 120))
            label_y = cell_top + TILE_SIZE + 3
            draw.text((cell_left, label_y), _fit_text(draw, f"{code} · {window}x{window}", font, CELL - 4),
                      fill=(48, 66, 60), font=font)
            draw.text((cell_left, label_y + 14), _fit_text(draw, caption, font, CELL - 4),
                      fill=border, font=font)
    return grid_top + GRID_SIDE * CELL + (GRID_SIDE - 1) * GAP + 36


def _draw_manifest(img, draw, manifest, top):
    width = img.width
    font = ImageFont.load_default(size=13)
    head_font = ImageFont.load_default(size=16)
    draw.text((MARGIN, top), "Spot manifest · original read and independent re-read remain queryable",
              fill=(22, 38, 34), font=head_font)
    y = top + 30
    x_spot, x_pixel, x_status, x_window, x_slot, x_replay = (
        MARGIN, MARGIN + 178, MARGIN + 282, MARGIN + 420, MARGIN + 502, width - MARGIN - 96,
    )
    for x, label in ((x_spot, "Spot"), (x_pixel, "Pixel x,y"), (x_status, "Status"),
                     (x_window, "Window"), (x_slot, "Slot / reason"), (x_replay, "Re-read")):
        draw.text((x, y), label, fill=(96, 104, 96), font=font)
    y += 22
    for row in manifest["spots"]:
        if y > img.height - 30:
            draw.text((MARGIN, y), "Further spots are listed in the JSON handover manifest.",
                      fill=(168, 60, 48), font=font)
            break
        colour = CATEGORY_BORDER.get(row["category"], (120, 120, 120))
        cells = (
            (x_spot, row["title"], x_pixel - x_spot - 12, (48, 66, 60)),
            (x_pixel, f"{row['pixel'][0]},{row['pixel'][1]}", x_status - x_pixel - 12, (48, 66, 60)),
            (x_status, row["category"].replace("_", " "), x_window - x_status - 12, colour),
            (x_window, f"{row['complete_window']}x{row['complete_window']}", x_slot - x_window - 12, (48, 66, 60)),
            (x_slot, (row["slot"] or "—") + "  " + row["reason"], x_replay - x_slot - 12, (48, 66, 60)),
            (x_replay, "OK" if row["replay_matches"] else "DIFFERS", 90,
             (47, 110, 81) if row["replay_matches"] else (168, 60, 48)),
        )
        for x, value, max_width, text_colour in cells:
            draw.text((x, y), _fit_text(draw, value, font, max_width), fill=text_colour, font=font)
        draw.line((MARGIN, y + 18, width - MARGIN, y + 18), fill=(224, 228, 218), width=1)
        y += 20
    return y


def _header_height():
    # Header returns at y=134; see _header.
    return 134


def _legend_height():
    # Two wrapped rows (26 px each) starting at top, then a note line and padding.
    return 2 * 26 + 4 + 24


def _plate_height():
    grid = GRID_SIDE * CELL + (GRID_SIDE - 1) * GAP
    return 30 + grid + 36


def _manifest_height(spot_count):
    return 30 + 22 + spot_count * 20 + 40


def render_handoff_png(frame, manifest):
    width = 2 * MARGIN + GRID_SIDE * CELL + (GRID_SIDE - 1) * GAP
    height = (_header_height() + _legend_height()
              + PLATE_COUNT * _plate_height() + 24
              + _manifest_height(len(manifest["spots"])))
    img = Image.new("RGB", (width, height), (248, 246, 238))
    draw = ImageDraw.Draw(img)
    y = _header(draw, width, frame, manifest["counts"])
    y = _legend(draw, width, y)
    for letter in ("A", "B"):
        y = _draw_plate(img, draw, frame, manifest, letter, y)
    _draw_manifest(img, draw, manifest, y + 12)
    return png_bytes(np.asarray(img))


def handover_sheet(frame, spots):
    manifest = build_handoff(frame, spots)
    return render_handoff_png(frame, manifest), manifest

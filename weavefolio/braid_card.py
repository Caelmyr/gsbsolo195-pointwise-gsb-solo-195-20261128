"""Procedural three-strand braid cards and their photograph reader.

The card follows the customer's fixed geometry: rows begin at y = 14 and step
20 pixels downward.  The left (old braid) panel reads lines x = 18, 38, 58 and
the right (eye buckle board) panel reads lines x = 92, 112, 132, with a green
pin one row-pitch beside each pinned row.  Colours are read from actual frame
pixels inside small detector windows; pixels outside the support mask stay
unknown rather than being substituted.
"""

from dataclasses import dataclass
from datetime import timedelta

import numpy as np
from PIL import Image, ImageDraw

from .braid import GENERATORS, step_slot
from .frame import Frame, Scene
from .values import InputError, integer


CARD_WIDTH, CARD_HEIGHT = 240, 210
LEFT_LINES = (18, 38, 58)
RIGHT_LINES = (92, 112, 132)
PIN_X = 148
TOP_Y = 14
ROW_PITCH = 20
ROW_COUNT = 8

PAPER = (236, 232, 218)
RED = (196, 58, 48)
BLUE = (52, 92, 190)
BEIGE = (214, 190, 132)
GREEN = (46, 178, 64)
GRAY = (128, 126, 118)
CLAMP = (52, 55, 60)
INK = (64, 60, 52)
ROPE_WIDTH = 5
SAMPLE_RADIUS = 2
ROPE_RGB = (RED, BLUE, BEIGE)

REFERENCE = {
    "red": np.array(RED, dtype=float),
    "blue": np.array(BLUE, dtype=float),
    "beige": np.array(BEIGE, dtype=float),
    "green": np.array(GREEN, dtype=float),
    "gray": np.array(GRAY, dtype=float),
    "paper": np.array(PAPER, dtype=float),
    "clamp": np.array(CLAMP, dtype=float),
}
ROPE_COLOURS = {"red": 0, "blue": 1, "beige": 2}
COLOUR_MATCH_LIMIT = 78.0


@dataclass(frozen=True)
class CardGeometry:
    top_y: int
    pitch: int
    rows: int
    left_lines: tuple
    right_lines: tuple
    pin_x: int

    def row_y(self, index):
        return self.top_y + index * self.pitch

    def payload(self):
        return {
            "top_y": self.top_y, "row_pitch": self.pitch, "row_count": self.rows,
            "left_lines": list(self.left_lines), "right_lines": list(self.right_lines),
            "pin_x": self.pin_x,
        }


def geometry(options):
    top = integer(options.get("braid_top_y", TOP_Y), "First braid row y", 0, 400)
    pitch = integer(options.get("braid_row_pitch", ROW_PITCH), "Braid row pitch", 4, 80)
    rows = integer(options.get("braid_rows", ROW_COUNT), "Braid row count", 2, 16)
    lines_left = _line_set(options.get("left_lines", list(LEFT_LINES)), "Left panel lines")
    lines_right = _line_set(options.get("right_lines", list(RIGHT_LINES)), "Right panel lines")
    pin_x = integer(options.get("pin_x", PIN_X), "Green pin column", 0, CARD_WIDTH - 1)
    if top + (rows - 1) * pitch >= CARD_HEIGHT:
        raise InputError("The braid rows must fit inside the detector image.")
    return CardGeometry(top, pitch, rows, tuple(lines_left), tuple(lines_right), pin_x)


def _line_set(value, label):
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise InputError(f"{label} must list three detector columns.")
    lines = [integer(item, label, 0, CARD_WIDTH - 1) for item in value]
    if lines != sorted(lines) or len(set(lines)) != 3:
        raise InputError(f"{label} must be three strictly increasing columns.")
    return lines


def classify_pixel(rgb, valid):
    pixels = rgb[valid]
    if len(pixels) < 4:
        return None
    median = np.median(pixels.astype(float), axis=0)
    labels = tuple(REFERENCE)
    distances = [float(np.linalg.norm(median - REFERENCE[name])) for name in labels]
    nearest = int(np.argmin(distances))
    if distances[nearest] > COLOUR_MATCH_LIMIT:
        return None
    return labels[nearest]


def window(frame, x, y, radius=SAMPLE_RADIUS):
    height, width = frame.shape
    x0, x1 = max(0, x - radius), min(width, x + radius + 1)
    y0, y1 = max(0, y - radius), min(height, y + radius + 1)
    return classify_pixel(frame.rgb[y0:y1, x0:x1], frame.valid[y0:y1, x0:x1])


def _draw_strand(draw, points, colour, width):
    draw.line(points, fill=colour, width=width, joint="curve")
    for x, y in points:
        draw.ellipse((x - width // 2, y - width // 2, x + width // 2, y + width // 2), fill=colour)


def _strand_geometry(word, columns, geo):
    """Return per-row strand columns and the over-strand colour at each step."""
    arrangement = [0, 1, 2]
    row_columns = [{colour: columns[arrangement.index(colour)] for colour in (0, 1, 2)}]
    over_by_row = {}
    for row in range(geo.rows):
        step = word[row] if row < len(word) else "none"
        if step in GENERATORS:
            slot = step_slot(step)
            left_colour, right_colour = arrangement[slot], arrangement[slot + 1]
            over_by_row[row] = left_colour if step in ("s1", "s2") else right_colour
            arrangement[slot], arrangement[slot + 1] = arrangement[slot + 1], arrangement[slot]
        row_columns.append({colour: columns[arrangement.index(colour)] for colour in (0, 1, 2)})
    return row_columns, over_by_row


def _draw_braid(draw, word, columns, geo):
    """Draw strands as vertical runs with a horizontal step on each crossing row.

    On a crossing row the over-strand runs straight across both adjacent line
    columns, while the under-strand breaks behind it.  A reader sampling the
    three line columns therefore sees the over-strand's rope colour twice.
    Vertical runs are painted first; every crossing band then paints its under
    strand before its over-strand so the junction shows the true top rope.
    """
    row_columns, over_by_row = _strand_geometry(word, columns, geo)
    band = max(2, geo.pitch // 5)
    crossing_rows = {row for row, step in enumerate(word) if step in GENERATORS}

    # Pass 1: vertical straight runs and the approach lines of crossing strands.
    for row in range(geo.rows):
        y0 = geo.row_y(row)
        y1 = geo.row_y(row + 1) if row + 1 < geo.rows else y0 + 16
        step = word[row] if row < len(word) else "none"
        if step not in GENERATORS:
            for colour in (0, 1, 2):
                x = row_columns[row][colour]
                top = (geo.row_y(row - 1) if row else y0 - 8)
                bottom = (geo.row_y(row + 1) if row + 1 < geo.rows else y0 + 16)
                _draw_strand(draw, [(x, top), (x, bottom)], ROPE_RGB[colour], ROPE_WIDTH)
            continue
        slot = step_slot(step)
        pair = _pair_colours(word, row, slot)
        for colour in pair:
            x0, x1 = row_columns[row][colour], row_columns[row + 1][colour]
            top = geo.row_y(row - 1) if row else y0 - 8
            _draw_strand(draw, [(x0, top), (x0, y0 - band)], ROPE_RGB[colour], ROPE_WIDTH)
            next_step = word[row + 1] if row + 1 < len(word) else "none"
            bottom = (geo.row_y(row + 2) - band if next_step in GENERATORS
                      else geo.row_y(row + 1) if row + 1 < geo.rows else y0 + 16)
            _draw_strand(draw, [(x1, y0 + band), (x1, bottom)],
                         ROPE_RGB[colour], ROPE_WIDTH)
        # The third strand continues straight through the band and whole gap.
        third = next(colour for colour in (0, 1, 2) if colour not in pair)
        x = row_columns[row][third]
        top = geo.row_y(row - 1) if row else y0 - 8
        bottom = geo.row_y(row + 1) if row + 1 < geo.rows else y0 + 16
        _draw_strand(draw, [(x, top), (x, bottom)], ROPE_RGB[third], ROPE_WIDTH)

    # Pass 2: crossing bands, under-strand first and over-strand on top.
    for row in sorted(crossing_rows):
        step = word[row]
        y = geo.row_y(row)
        slot = step_slot(step)
        over = over_by_row[row]
        under = next(colour for colour in _pair_colours(word, row, slot) if colour != over)
        under_x0, under_x1 = row_columns[row][under], row_columns[row + 1][under]
        over_x0, over_x1 = row_columns[row][over], row_columns[row + 1][over]
        midpoint = (over_x0 + over_x1) // 2
        _draw_strand(draw, [(under_x0, y), (midpoint - ROPE_WIDTH, y)],
                     ROPE_RGB[under], ROPE_WIDTH)
        _draw_strand(draw, [(midpoint + ROPE_WIDTH, y), (under_x1, y)],
                     ROPE_RGB[under], ROPE_WIDTH)
        _draw_strand(draw, [(over_x0, y), (over_x1, y)], ROPE_RGB[over], ROPE_WIDTH + 1)
    return over_by_row


def _pair_colours(word, row, slot):
    arrangement = [0, 1, 2]
    for index in range(row):
        step = word[index]
        if step in GENERATORS:
            current = step_slot(step)
            arrangement[current], arrangement[current + 1] = arrangement[current + 1], arrangement[current]
    return arrangement[slot], arrangement[slot + 1]


def _draw_clamps(draw):
    for left, right in ((8, 68), (84, 158)):
        draw.rectangle((left, 0, right, 8), fill=CLAMP)
        draw.rectangle((left, CARD_HEIGHT - 16, right, CARD_HEIGHT - 8), fill=CLAMP)


def _draw_eyes(draw, eyes, geo):
    for pin, slot, colour in eyes:
        y = geo.row_y(pin)
        x = (geo.right_lines[slot] + geo.right_lines[slot + 1]) // 2
        draw.polygon(((x, y - 5), (x + 5, y), (x, y + 5), (x - 5, y)),
                     fill=RED if colour == 0 else BLUE)


def braid_card_image(word, eyes, pins):
    """Render the order card: old braid left, pinned eye board right."""
    geo = CardGeometry(TOP_Y, ROW_PITCH, ROW_COUNT, LEFT_LINES, RIGHT_LINES, PIN_X)
    image = Image.new("RGB", (CARD_WIDTH, CARD_HEIGHT), PAPER)
    draw = ImageDraw.Draw(image)

    draw.text((12, CARD_HEIGHT - 32), "OLD BRAID", fill=INK)
    draw.text((92, CARD_HEIGHT - 32), "EYE BOARD", fill=INK)
    for x in geo.right_lines:
        draw.line((x, geo.top_y - 6, x, geo.row_y(geo.rows - 1) + 6), fill=GRAY, width=2)
    for pin in pins:
        y = geo.row_y(pin)
        draw.ellipse((geo.pin_x - 4, y - 4, geo.pin_x + 4, y + 4), fill=GREEN)
    _draw_eyes(draw, eyes, geo)
    _draw_clamps(draw)
    _draw_braid(draw, word, list(geo.left_lines), geo)
    return np.asarray(image)


def braid_demo_frame(when):
    # The old braid shows red then blue at the two flower rows.  The order asks
    # blue then red, so retaining both flowers requires an equivalent braid word.
    word = ["s1", "s2", "s1", "s2-", "s1-", "s2", "s1"]
    eyes = ((0, 0, 1), (1, 1, 0))
    pins = tuple(range(len(word)))
    rgb = braid_card_image(word, eyes, pins)
    scene = Scene.read({
        "name": "B3 · Original braid order card",
        "captured_at": when.isoformat(),
        "orientation": "upright",
        "light_mode": "reflected",
        "instrument": "B3 braid copy readhead",
        "specimen_kind": "fabric-stock",
        "specimen_part": "whole-specimen",
        "mm_per_pixel": .12,
        "notes": "Procedural three-strand braid and pinned eye buckle board.",
    }, synthetic=True)
    return Frame(rgb, np.ones(rgb.shape[:2], dtype=bool), scene), word, eyes, pins


def _crossing_step(arrangement, slot, over_colour):
    left_colour, right_colour = arrangement[slot], arrangement[slot + 1]
    if over_colour == left_colour:
        return "s1" if slot == 0 else "s2"
    if over_colour == right_colour:
        return "s1-" if slot == 0 else "s2-"
    return "unknown"


def read_left_panel(frame, geo, lines=None):
    """Read one row label per panel row from the visible over-strand.

    The strand arrangement is initialised from the rope colours actually seen
    at the top of the panel, so a braid whose first row already crosses is read
    correctly without assuming the canonical red-blue-beige top order.
    """
    lines = tuple(lines if lines is not None else geo.left_lines)
    # The three ropes enter the clamps from the top in the fixed canonical
    # red-blue-beige order; that prior anchors the first crossing row.
    arrangement = [0, 1, 2]
    initialised = True
    rows, detail = [], []
    for row in range(geo.rows):
        y = geo.row_y(row)
        samples = [window(frame, x, y) for x in lines]
        distinct = {ROPE_COLOURS[sample] for sample in samples if sample in ROPE_COLOURS}
        # Rope colours are fixed identities: a row showing all three ropes lets
        # us realign the arrangement even after a clamp-hidden crossing.
        if len(distinct) == 3 and all(sample in ROPE_COLOURS for sample in samples):
            arrangement = [ROPE_COLOURS[sample] for sample in samples]
            initialised = True
        if any(sample is None for sample in samples):
            step = "unknown"
        else:
            step = "none"
            for slot in (0, 1):
                pair = (samples[slot], samples[slot + 1])
                if pair[0] is not None and pair[0] == pair[1] and pair[0] in ROPE_COLOURS:
                    step = _crossing_step(arrangement, slot, ROPE_COLOURS[pair[0]]) if initialised else "unknown"
                    break
            if step == "none" and any(sample not in ROPE_COLOURS for sample in samples):
                step = "unknown"
        if step in GENERATORS:
            slot = step_slot(step)
            arrangement[slot], arrangement[slot + 1] = arrangement[slot + 1], arrangement[slot]
            initialised = True
        rows.append(step)
        detail.append({"row": row, "y": y, "samples": samples, "step": step})
    return rows, detail


def read_right_board(frame, geo):
    pins, eyes = [], []
    for row in range(geo.rows):
        y = geo.row_y(row)
        if window(frame, geo.pin_x, y, radius=3) == "green":
            pins.append(row)
        for slot in (0, 1):
            x = (geo.right_lines[slot] + geo.right_lines[slot + 1]) // 2
            label = window(frame, x, y, radius=3)
            if label in ("red", "blue"):
                eyes.append({"pin": row, "slot": slot, "colour": ROPE_COLOURS[label]})
    return pins, eyes


def annotation_mask(frame, geo, rows, pins, lines=None):
    lines = tuple(lines if lines is not None else geo.left_lines)
    mask = np.zeros(frame.shape, dtype=bool)
    for row, step in enumerate(rows):
        if step in GENERATORS:
            y = geo.row_y(row)
            mask[max(0, y - 4):y + 5, min(lines):max(lines) + 1] = True
    for pin in pins:
        y = geo.row_y(pin)
        mask[max(0, y - 4):y + 5, geo.pin_x - 4:geo.pin_x + 5] = True
    return mask


def unknown_mask(frame, geo, rows, lines=None):
    lines = tuple(lines if lines is not None else geo.left_lines)
    mask = np.zeros(frame.shape, dtype=bool)
    for row, step in enumerate(rows):
        if step == "unknown":
            y = geo.row_y(row)
            mask[max(0, y - 6):y + 7, min(lines):max(lines) + 1] = True
    return mask


def measurement_plane(frame, geo, rows, pins, lines=None):
    lines = tuple(lines if lines is not None else geo.left_lines)
    plane = np.full(frame.shape, 0.15, dtype=float)
    for row, step in enumerate(rows):
        y = geo.row_y(row)
        if step in GENERATORS:
            plane[max(0, y - 5):y + 6, min(lines):max(lines) + 1] = 0.85
        elif step == "unknown":
            plane[max(0, y - 5):y + 6, min(lines):max(lines) + 1] = 0.5
    for pin in pins:
        y = geo.row_y(pin)
        plane[max(0, y - 4):y + 5, geo.pin_x - 4:geo.pin_x + 5] = 1.0
    return plane


def receipt_frame(when, word, eyes, pins):
    """Render a returned braid lying on the right board for receipt testing."""
    geo = CardGeometry(TOP_Y, ROW_PITCH, ROW_COUNT, LEFT_LINES, RIGHT_LINES, PIN_X)
    image = Image.new("RGB", (CARD_WIDTH, CARD_HEIGHT), PAPER)
    draw = ImageDraw.Draw(image)
    for x in geo.right_lines:
        draw.line((x, geo.top_y - 6, x, geo.row_y(geo.rows - 1) + 6), fill=GRAY, width=2)
    for pin in pins:
        y = geo.row_y(pin)
        draw.ellipse((geo.pin_x - 4, y - 4, geo.pin_x + 4, y + 4), fill=GREEN)
    _draw_eyes(draw, eyes, geo)
    _draw_clamps(draw)
    _draw_braid(draw, word, list(geo.right_lines), geo)
    draw.text((92, CARD_HEIGHT - 32), "RETURNED BRAID", fill=INK)
    scene = Scene.read({
        "name": "B3 · Returned braid on eye board",
        "captured_at": (when + timedelta(minutes=40)).isoformat(),
        "orientation": "upright",
        "light_mode": "reflected",
        "instrument": "B3 braid receipt readhead",
        "specimen_kind": "fabric-stock",
        "specimen_part": "whole-specimen",
        "mm_per_pixel": .12,
        "notes": "Procedural returned braid on the pinned eye board.",
    }, synthetic=True)
    return Frame(np.asarray(image), np.ones((CARD_WIDTH, CARD_HEIGHT), dtype=bool), scene)

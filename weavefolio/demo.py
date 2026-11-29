"""Procedural fabric-frame stop records and independently measured bridge cards."""
from datetime import datetime, timedelta, timezone

import numpy as np
from PIL import Image, ImageDraw

from .frame import Frame, Scene
from .braid_card import braid_demo_frame


WIDTH, HEIGHT = 466, 288
TRAINING_SOURCE = "weavefolio-frame-f17-v1"
TRAINING_LABEL = "F-17 · Weaving frame scales"


def gauge_photo(index):
    y, x = np.indices((HEIGHT, WIDTH))
    chart = np.full((HEIGHT, WIDTH, 3), [47, 53, 54], dtype=float)
    sheet = (x >= 43) & (x <= 429) & (y >= 38) & (y <= 249)
    thread = 4 * np.sin(x * np.pi / 3) + 3.7 * np.sin(y * np.pi / 4)
    chart[sheet] = [211, 205, 183]
    chart[sheet] += thread[sheet, None]
    if index == 0:
        rows = (70, 87, 104, 121, 138, 156, 173, 190)
        values = (1, 1, 1, 4, 2, 7, 0, 3)
        labels = ("A MIN", "A MAX", "B MIN", "B MAX", "C MIN", "C MAX", "D MIN", "D MAX")
    else:
        rows = (82, 110, 138, 167)
        values = ((3, 1, 5, 1), (3, 1, 4, 2), (2, 1, 2, 1))[index - 1]
        labels = ("AB", "BC", "CD", "DA")
    for row, value in zip(rows, values):
        chart[(x >= 154) & (x <= 172) & (abs(y - row) <= 3)] = [121, 119, 116]
        chart[(x == 157 + 2 * value) & (y == row)] = [46, 187, 59]
    dark = (x - 96) ** 2 + (y - 192) ** 2 < 70
    chart[dark] = [58, 65, 57]
    for col, color in ((78, [72, 99, 137]), (384, [161, 90, 59]), (408, [106, 137, 110])):
        chart[(abs(x - col) < 7) & (y >= 49) & (y <= 220)] = color
    result = Image.fromarray(np.rint(chart.clip(0, 255)).astype(np.uint8))
    draw = ImageDraw.Draw(result)
    draw.text((90, 43), "F-17 / WARP FRAME CALIBRATION", fill=(62, 60, 49))
    for row, label in zip(rows, labels):
        draw.text((96, row - 4), label, fill=(62, 60, 49))
    draw.text((97, 230), "NATIVE TICKS   /   WOVEN PANEL FRAME", fill=(62, 60, 49))
    return np.asarray(result)


def survey_frames():
    when = datetime(2026, 11, 28, 9, 0, tzinfo=timezone.utc)
    labels = (
        "F-17 · Original warp register",
        "F-17 · First frame bridge card",
        "F-17 · Second frame bridge card",
        "F-17 · Fabric stock reference",
    )
    frames = []
    for index, label in enumerate(labels):
        native = np.ones((HEIGHT, WIDTH), dtype=bool)
        if index in (1, 2):
            native[225:228, 58 + index * 12:69 + index * 12] = False
        scene = Scene.read({
            "name": label,
            "captured_at": (when + timedelta(minutes=index * 5)).isoformat(),
            "orientation": "upright",
            "light_mode": "reflected",
            "instrument": "F-17 textile bridge readhead",
            "specimen_kind": "mount-register" if index == 0 else "bridge-receipt" if index < 3 else "fabric-stock",
            "specimen_part": "woven-field",
            "mm_per_pixel": .1,
            "notes": "Procedural frame and bridge-scale marks with separate acquisition support.",
        }, synthetic=True)
        frames.append(Frame(gauge_photo(index), native, scene))
    braid_frame, _, _, _ = braid_demo_frame(when + timedelta(minutes=30))
    frames.append(braid_frame)
    return frames

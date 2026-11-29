#!/usr/bin/env python3
"""End-to-end exercise of the dye-order operations through the Flask API."""
import io
import json
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, "/workspace")

from weavefolio.web import create_app
from weavefolio.frame import Frame, Scene
from weavefolio.store import WorkspaceStore


def png_bytes(rgb):
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    buf.seek(0)
    return buf


def support_bytes(valid):
    buf = io.BytesIO()
    Image.fromarray(valid.astype(np.uint8) * 255, mode="L").save(buf, format="PNG")
    buf.seek(0)
    return buf


def build_frame(grid, cell=8, missing=()):
    rows, cols = len(grid), len(grid[0])
    h, w = rows * cell, cols * cell
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    valid = np.ones((h, w), dtype=bool)
    for r, line in enumerate(grid):
        for c, ch in enumerate(line):
            rgb[r * cell:(r + 1) * cell, c * cell:(c + 1) * cell] = (
                [236, 233, 221] if ch == "W" else [38, 52, 96]
            )
    for r, c in missing:
        valid[r * cell:(r + 1) * cell, c * cell:(c + 1) * cell] = False
    scene = Scene.read({
        "name": "handkerchief true draft", "orientation": "upright", "light_mode": "reflected",
        "instrument": "test camera", "specimen_kind": "fabric-stock", "specimen_part": "whole-specimen",
        "mm_per_pixel": .1, "captured_at": "2026-11-29T08:00:00+00:00",
    }, synthetic=True)
    return Frame(rgb, valid, scene)


def main():
    store = WorkspaceStore("/tmp/clamp-dye-e2e")
    app = create_app("/tmp/clamp-dye-e2e")
    client = app.test_client()

    survey = client.post("/api/workspaces", json={"title": "Jiaxie batch", "location": "Pavilion"})
    assert survey.status_code == 201, survey.data
    survey_id = survey.get_json()["id"]

    # A 6x6 true draft with flowers on the top row and four corners.
    grid = [
        ["W", "W", "B", "B", "W", "W"],
        ["B", "B", "B", "B", "B", "B"],
        ["B", "W", "B", "B", "W", "B"],
        ["B", "W", "B", "B", "W", "B"],
        ["B", "B", "B", "B", "B", "B"],
        ["W", "W", "B", "B", "W", "W"],
    ]
    frame = build_frame(grid)
    upload = client.post(
        f"/api/workspaces/{survey_id}/captures",
        data={"photo": (png_bytes(frame.rgb), "draft.png"), "support": (support_bytes(frame.valid), "support.png"),
              "orientation": "upright", "light_mode": "reflected", "specimen_kind": "fabric-stock",
              "specimen_part": "whole-specimen", "mm_per_pixel": ".1", "name": "True draft",
              "captured_at": "2026-11-29T08:00:00+00:00", "instrument": "test camera"},
        content_type="multipart/form-data",
    )
    assert upload.status_code == 201, upload.data
    capture_id = upload.get_json()["id"]

    # Missing-measurement reporting.
    broken = build_frame(grid, missing=((2, 2),))
    up2 = client.post(
        f"/api/workspaces/{survey_id}/captures",
        data={"photo": (png_bytes(broken.rgb), "draft2.png"), "support": (support_bytes(broken.valid), "support2.png"),
              "orientation": "upright", "light_mode": "reflected", "specimen_kind": "fabric-stock",
              "specimen_part": "whole-specimen", "mm_per_pixel": ".1", "name": "Draft with gap",
              "captured_at": "2026-11-29T09:00:00+00:00", "instrument": "test camera"},
        content_type="multipart/form-data",
    )
    gap_id = up2.get_json()["id"]
    gap_preview = client.post(f"/api/workspaces/{survey_id}/measure", json={
        "operation": "clamp-dye-order", "captures": [gap_id],
        "params": {"cell_px": 8, "white_light_floor": 65}, "save": False,
    })
    gap_report = gap_preview.get_json()["report"]
    print("gap missing:", gap_report["missing_original_measurements"])
    assert gap_report["missing_original_measurements"] == [{"row": 2, "column": 2}]

    # Save the real order with the collar preference.
    saved = client.post(f"/api/workspaces/{survey_id}/measure", json={
        "operation": "clamp-dye-order", "captures": [capture_id],
        "params": {"cell_px": 8, "white_light_floor": 65, "wear_preference": "collar"}, "save": True,
    })
    assert saved.status_code == 201, saved.data
    result = saved.get_json()
    order_report = result["report"]
    result_id = result["id"]
    stats = order_report["statistics"]
    print("statistics:", json.dumps(stats, indent=2))
    print("practical orders:")
    for entry in order_report["practical_orders"]:
        print("  ", {k: entry[k] for k in ("clamp_count", "extra_white_count", "fold_count", "care_zones")})
    print("fold steps:", *order_report["fold_steps"], sep="\n  ")
    print("clamp steps:", *order_report["clamp_steps"], sep="\n  ")
    print("care:", order_report["care_summary"])
    assert stats["flower_cells"] == 12 and stats["indigo_ground_cells"] == 24
    # Every flower must be white in the opened pattern.
    flowers = {(c["row"], c["column"]) for c in order_report["pattern_cells"] if c["kind"] == "flower"}
    for cell in order_report["opened_pattern"]:
        if (cell["row"], cell["column"]) in flowers:
            assert cell["result"] == "white"
    assert len(order_report["kept_indigo_positions"]) + stats["extra_white_cells"] == 24

    # Saved-result readback and layers.
    detail = client.get(f"/api/results/{result_id}")
    assert detail.status_code == 200
    layers = client.get(f"/api/results/{result_id}/layers").get_json()["layers"]
    assert "selection" in layers
    view = client.get(f"/api/results/{result_id}/view.png")
    assert view.status_code == 200 and view.headers["Content-Type"] == "image/png"

    # Reproduction matches.
    repro = client.post(f"/api/results/{result_id}/reproduce", json={})
    assert repro.status_code == 200 and repro.get_json()["match"], repro.data

    # Repeat check on the actual opened scarf: a separately captured finished cloth.
    guide = order_report["guidance"]
    opened = build_frame(grid)
    up_opened = client.post(
        f"/api/workspaces/{survey_id}/captures",
        data={"photo": (png_bytes(opened.rgb), "opened.png"),
              "support": (support_bytes(opened.valid), "support-opened.png"),
              "orientation": "upright", "light_mode": "reflected", "specimen_kind": "fabric-stock",
              "specimen_part": "whole-specimen", "mm_per_pixel": ".1", "name": "Opened scarf",
              "captured_at": "2026-11-29T11:00:00+00:00", "instrument": "test camera"},
        content_type="multipart/form-data",
    )
    assert up_opened.status_code == 201, up_opened.data
    opened_id = up_opened.get_json()["id"]
    repeat_ok = client.post(f"/api/workspaces/{survey_id}/measure", json={
        "operation": "clamp-dye-repeat", "captures": [capture_id, opened_id],
        "params": {"clamp_finding": guide, "rack_clamp_count": stats["clamp_count"]}, "save": False,
    })
    assert repeat_ok.status_code == 200, repeat_ok.data
    decision = repeat_ok.get_json()["report"]["decision"]
    print("repeat decision:", decision)
    assert decision["usable"]

    # Repeat with too many rack clamps.
    repeat_over = client.post(f"/api/workspaces/{survey_id}/measure", json={
        "operation": "clamp-dye-repeat", "captures": [capture_id, opened_id],
        "params": {"clamp_finding": guide, "rack_clamp_count": stats["clamp_count"] + 1}, "save": False,
    })
    over_decision = repeat_over.get_json()["report"]["decision"]
    print("over-clamp decision:", over_decision)
    assert not over_decision["usable"] and over_decision["rack_clamp_count_over"]

    # Repeat with a dyed-wrong cell: use a single-flower draft so the flower is
    # alone in its clamp and a dark result cannot be masked by other layers.
    single_grid = [["W", "B"], ["B", "B"]]
    single = build_frame(single_grid, cell=8)
    up_single = client.post(
        f"/api/workspaces/{survey_id}/captures",
        data={"photo": (png_bytes(single.rgb), "single.png"),
              "support": (support_bytes(single.valid), "support-single.png"),
              "orientation": "upright", "light_mode": "reflected", "specimen_kind": "fabric-stock",
              "specimen_part": "whole-specimen", "mm_per_pixel": ".1", "name": "Single flower draft",
              "captured_at": "2026-11-29T10:30:00+00:00", "instrument": "test camera"},
        content_type="multipart/form-data",
    )
    single_id = up_single.get_json()["id"]
    single_saved = client.post(f"/api/workspaces/{survey_id}/measure", json={
        "operation": "clamp-dye-order", "captures": [single_id],
        "params": {"cell_px": 8, "white_light_floor": 65}, "save": True,
    })
    single_order = single_saved.get_json()["report"]
    assert single_order["statistics"]["clamp_count"] == 1
    wrong_grid = [["B", "B"], ["B", "B"]]
    wrong = build_frame(wrong_grid, cell=8)
    up3 = client.post(
        f"/api/workspaces/{survey_id}/captures",
        data={"photo": (png_bytes(wrong.rgb), "wrong.png"), "support": (support_bytes(wrong.valid), "support3.png"),
              "orientation": "upright", "light_mode": "reflected", "specimen_kind": "fabric-stock",
              "specimen_part": "whole-specimen", "mm_per_pixel": ".1", "name": "Dyed wrong",
              "captured_at": "2026-11-29T10:00:00+00:00", "instrument": "test camera"},
        content_type="multipart/form-data",
    )
    wrong_id = up3.get_json()["id"]
    repeat_bad = client.post(f"/api/workspaces/{survey_id}/measure", json={
        "operation": "clamp-dye-repeat", "captures": [single_id, wrong_id],
        "params": {"clamp_finding": single_order["guidance"], "rack_clamp_count": 1}, "save": False,
    })
    bad_report = repeat_bad.get_json()["report"]
    print("wrong cells:", bad_report["dyed_wrong_cells"])
    print("flower failures:", bad_report["statistics"]["flower_failures"])
    assert not bad_report["decision"]["usable"]
    assert bad_report["statistics"]["flower_failures"] == 1
    assert any(c["row"] == 0 and c["column"] == 0 for c in bad_report["dyed_wrong_cells"])

    # Eligibility for review: four or more valid pixels, no blocking decision.
    review = client.post(f"/api/results/{result_id}/review", json={
        "status": "verified", "reviewer": "AB", "revision": 0,
    })
    print("review:", review.status_code, review.get_json()["eligibility"]["reason"])
    assert review.status_code == 201

    # Findings search lists the new tool under the Fabric stock group.
    found = client.get(f"/api/workspaces/{survey_id}/findings?query=dye")
    names = [item["title"] for item in found.get_json()["items"]]
    print("findings:", names)
    assert "Folded square-clamp dye order" in names
    print("E2E OK")


if __name__ == "__main__":
    main()

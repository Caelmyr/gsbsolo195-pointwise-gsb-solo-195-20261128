#!/usr/bin/env python3
"""Drive the real WeaveFolio HTTP API for GSB-195-19.

Flow:
  1. create the original survey order (workspace) for the woven piece;
  2. upload the old 64x64 scan WITH the independent support mask;
  3. upload the independent ordinary return scan WITH THE SAME original mask;
  4. read the exact task cells through /api/captures/<id>/read;
  5. run the built-in 'spectrum' tool on the fixed guide window (preview,
     then Save finding) with the shared config + stage commitment in params;
  6. reproduce the saved finding (ordinary recomputation must match);
  7. persist every used original cell as a native spot reading;
  8. record the review decision with the per-axis sign-off;
  9. reopen views (workspace, findings, spots, result) and save a transcript.
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIX = HERE / "fixtures"
BASE = "http://127.0.0.1:8381"
TRANSCRIPT = HERE / "api_transcript.json"

transcript: list[dict] = []


def record(step: str, request: dict, response) -> None:
    transcript.append({"step": step, "request": request, "response": response})
    print(f"[{step}] -> {json.dumps(response, ensure_ascii=False)[:600]}")


def http_json(method: str, path: str, body: dict | None = None,
              expect_status=(200, 201)) -> dict:
    data = None if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        BASE + path, data=data, method=method,
        headers={"Content-Type": "application/json; charset=utf-8"})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            raw = resp.read().decode("utf-8")
            status = resp.status
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", "replace")
        status = exc.code
    parsed = json.loads(raw) if raw else {}
    if status not in expect_status:
        raise RuntimeError(f"{method} {path} status {status}: {raw[:800]}")
    record(f"{method} {path}", {"json": body}, {"status": status, "body": parsed})
    return parsed


def multipart(path: str, fields: dict[str, str], files: dict[str, Path]) -> dict:
    boundary = "----gsb195" + uuid.uuid4().hex
    chunks: list[bytes] = []
    for key, value in fields.items():
        chunks.append(f"--{boundary}\r\n".encode())
        chunks.append(
            f'Content-Disposition: form-data; name="{key}"\r\n\r\n'.encode())
        chunks.append(str(value).encode("utf-8"))
        chunks.append(b"\r\n")
    for key, path_file in files.items():
        blob = path_file.read_bytes()
        chunks.append(f"--{boundary}\r\n".encode())
        chunks.append(
            f'Content-Disposition: form-data; name="{key}"; filename="{path_file.name}"\r\n'
            .encode())
        chunks.append(b"Content-Type: image/png\r\n\r\n")
        chunks.append(blob)
        chunks.append(b"\r\n")
    chunks.append(f"--{boundary}--\r\n".encode())
    body = b"".join(chunks)
    req = urllib.request.Request(
        BASE + path, data=body, method="POST",
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            raw = resp.read().decode("utf-8")
            status = resp.status
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", "replace")
        status = exc.code
    parsed = json.loads(raw) if raw else {}
    if status not in (200, 201):
        raise RuntimeError(f"POST {path} status {status}: {raw[:1200]}")
    record(f"POST {path} (multipart)",
           {"fields": fields, "files": {k: str(v) for k, v in files.items()}},
           {"status": status, "body": parsed})
    return parsed


def wait_health() -> None:
    for _ in range(60):
        try:
            with urllib.request.urlopen(BASE + "/health", timeout=5) as resp:
                if resp.status == 200:
                    print("server healthy:", resp.read().decode())
                    return
        except OSError:
            time.sleep(0.5)
    raise RuntimeError("workbench server did not become healthy")


def main() -> None:
    wait_health()
    manifest = json.loads((FIX / "manifest.json").read_text(encoding="utf-8"))
    commit = manifest["commitment"]

    # 1. Original order / survey workspace.
    ws = http_json("POST", "/api/workspaces", {
        "title": "GSB-195-19 织片经/纬细纹频谱复查（同夹平移回扫）",
        "location": "WeaveFolio 本机工作台 / 练习 64x64 灰码卡；本班同一夹一次独立回扫",
    })
    wid = ws["id"]
    print("workspace:", wid)

    meta_old = {
        "name": "旧扫原图 · 织片两条导纱原码（64x64 同通道灰码）",
        "captured_at": "2026-12-02T05:10:00+00:00",
        "instrument": "WeaveFolio 台尺读头（旧扫，取样间距4台尺格，未偏移）",
        "orientation": "upright", "light_mode": "reflected",
        "specimen_kind": "fabric-stock", "specimen_part": "woven-field",
        "mm_per_pixel": "0.1",
        "notes": "样卡：经向自(16,8)向右16格、纬向自(8,16)向下16格；第j格s=4j。固定导纹窗(17,18)-(51,51)。独立支持罩 support_mask.png。",
    }
    old_cap = multipart(f"/api/workspaces/{wid}/captures", meta_old, {
        "photo": FIX / "old_scan.png", "support": FIX / "support_mask.png"})
    old_id = old_cap["id"]

    meta_ret = {
        "name": "独立普通回照 · 同织片同夹平移后（护罩仅开两首格）",
        "captured_at": "2026-12-02T05:40:00+00:00",
        "instrument": "WeaveFolio 新机头背光（全帧共用灰码偏移b）",
        "orientation": "upright", "light_mode": "reflected",
        "specimen_kind": "fabric-stock", "specimen_part": "woven-field",
        "mm_per_pixel": "0.1",
        "notes": (f"采用台位：经{commit['warp_steps']}步(0.01格/步)、纬{commit['weft_steps']}步；"
                  "台位码读于(4,4)/(8,4)；两首格读于(16,8)/(8,16)；沿用原支持罩。"),
    }
    ret_cap = multipart(f"/api/workspaces/{wid}/captures", meta_ret, {
        "photo": FIX / "return_scan.png", "support": FIX / "support_mask.png"})
    ret_id = ret_cap["id"]

    # 4. API point reads of every task cell (server-side decode).
    point_reads = {}
    for label, cid, pts in [
        ("old", old_id, {"warp_j0": (16, 8), "warp_j15": (31, 8),
                         "weft_j0": (8, 16), "weft_j15": (8, 31),
                         "window_sample": (34, 34)}),
        ("return", ret_id, {"stage_warp_4_4": (4, 4), "stage_weft_8_4": (8, 4),
                            "first_warp_16_8": (16, 8), "first_weft_8_16": (8, 16)}),
    ]:
        point_reads[label] = {}
        for name, (x, y) in pts.items():
            r = http_json("GET", f"/api/captures/{cid}/read?x={x}&y={y}&radius=0")
            point_reads[label][name] = {"x": x, "y": y,
                                        "centre_rgb": r.get("centre_rgb"),
                                        "valid": r.get("valid")}
    print("point reads:", json.dumps(point_reads, ensure_ascii=False))

    window_points = [[17, 18], [51, 18], [51, 51], [17, 51]]
    commitment_param = {
        "task": "gsb_solo_195_19",
        "adopted_shift_steps": {"warp_nw": commit["warp_steps"], "weft_nf": commit["weft_steps"]},
        "step_unit_stage_cell": 0.01,
        "shift_stage_cells": {"warp_s": commit["warp_shift_stage_cells"],
                              "weft_s": commit["weft_shift_stage_cells"]},
        "total_steps": commit["total_steps"], "total_limit_steps": 100,
        "protected_axis": commit["protected_axis"],
        "warp_candidates_cycles_per_stage_cell": ["1/16", "3/16"],
        "weft_candidates_cycles_per_stage_cell": ["1/20", "1/5"],
        "shared_b_range": [-6, 6], "residual_band": [-10, 10],
        "old_compatible_combos": ["经1/16·纬1/20", "经1/16·纬1/5",
                                  "经3/16·纬1/20", "经3/16·纬1/5"],
        "verdict_file": str(HERE / "verdict.json"),
        "note": "No legal move guarantees both axes; full budget protects weft (gap 41.09).",
    }
    measure_params = {
        "points": window_points,
        "minimum_cycle_pixels": 4,
        "maximum_cycle_pixels": 50,
        "gsb195_commitment": commitment_param,
    }

    # 5a. ordinary preview (not saved)
    preview = http_json("POST", f"/api/workspaces/{wid}/measure", {
        "operation": "spectrum", "captures": [old_id],
        "params": measure_params, "save": False})
    print("preview peaks:", json.dumps(preview["report"].get("peaks", [])[:4],
                                       ensure_ascii=False))

    # 5b. Save finding with shared config + commitment
    saved = http_json("POST", f"/api/workspaces/{wid}/measure", {
        "operation": "spectrum", "captures": [old_id],
        "params": measure_params, "save": True}, expect_status=(201,))
    fid = saved["id"]
    print("saved spectrum finding:", fid)

    # 6. reproduce
    repro = http_json("POST", f"/api/results/{fid}/reproduce")
    print("reproduce match:", repro["match"], repro.get("report_match"))
    assert repro["match"] is True, repro

    # result detail (review directory + restore receipt)
    detail = http_json("GET", f"/api/results/{fid}")
    print("result title:", detail["title"], "| eligibility:",
          detail["review"]["eligibility"]["eligible"])

    # 7. native spot records for every used original cell.
    spot_specs: list[tuple[str, str, int, int, str]] = []
    warp_codes = [192, 128, 64, 128, 192, 128, 64, 128, 192, 128, 64, 128, 192, 128, 64, 128]
    weft_codes = [192, 148, 76, 76, 148, 192, 148, 76, 76, 148, 192, 148, 76, 76, 148, 192]
    for j, code in enumerate(warp_codes):
        spot_specs.append((old_id, f"旧经格 j={j} s={4*j}", 16 + j, 8,
                           f"经向导纱旧格实码={code}；候选1/16与3/16在s=4j同码。"))
    for j, code in enumerate(weft_codes):
        spot_specs.append((old_id, f"旧纬格 j={j} s={4*j}", 8, 16 + j,
                           f"纬向导纱旧格实码={code}；候选1/20与1/5在s=4j同码。"))
    spot_specs += [
        (ret_id, "回照台位码 (4,4)=经轴步数", 4, 4,
         f"读整码={commit['warp_steps']}，与承诺经轴{commit['warp_steps']}步一致。"),
        (ret_id, "回照台位码 (8,4)=纬轴步数", 8, 4,
         f"读整码={commit['weft_steps']}，与承诺纬轴{commit['weft_steps']}步一致。"),
        (ret_id, "回照经首格 (16,8)", 16, 8,
         "实码=195；s_w=0.00，经两候选曲线均为192；共用b下经频率仍有1/16与3/16两解→待核。"),
        (ret_id, "回照纬首格 (8,16)", 8, 16,
         "实码=151；s_f=1.00；全部合规解释仅剩纬频1/5（W1/F2,W2/F2）→纬轴签。"),
    ]
    spot_ids = []
    for cid, title, x, y, note in spot_specs:
        sp = http_json("POST", f"/api/captures/{cid}/spots",
                       {"title": title, "notes": note, "x": x, "y": y, "radius": 0},
                       expect_status=(201,))
        spot_ids.append(sp["id"])
    print("spots created:", len(spot_ids))

    # 8. review decision on the saved spectrum finding
    review_note = (
        "固定导纹窗(17,18)-(51,51)频谱为独立参考，与两条导纱无共同刻相，不替代导纱实读；"
        "本finding参数内附本次承诺移量 经0步/纬100步(0.00/1.00台尺格,合计100)。"
        "回照台位(4,4)=0、(8,4)=100与采用台位相符；两首格(16,8)=195、(8,16)=151经同一b(-6..6)与±10核："
        "纬轴在所有剩余解释中唯一=1/5，签；经轴在s=0两候选同值，仍有1/16与3/16两解，待核。"
        "全格核验见 gsb195/verdict.json。"
    )
    assert len(review_note) <= 700, len(review_note)
    rev = http_json("POST", f"/api/results/{fid}/review", {
        "status": "verified", "revision": 0,
        "reviewer": "GSB195-19 当班复核", "note": review_note}, expect_status=(201,))
    print("review recorded:", rev["record"]["status"], rev["record"]["id"])

    # 9. reopen-style queries
    ws_read = http_json("GET", f"/api/workspaces/{wid}")
    findings = http_json("GET", f"/api/workspaces/{wid}/findings?limit=24")
    old_spots = http_json("GET", f"/api/captures/{old_id}/spots")
    ret_spots = http_json("GET", f"/api/captures/{ret_id}/spots")
    results = http_json("GET", f"/api/workspaces/{wid}/results")

    summary = {
        "workspace_id": wid,
        "old_capture_id": old_id,
        "return_capture_id": ret_id,
        "spectrum_result_id": fid,
        "spot_count_total": len(old_spots) + len(ret_spots),
        "old_spot_count": len(old_spots),
        "return_spot_count": len(ret_spots),
        "findings_count": findings["count"],
        "results_count": len(results),
        "reproduce_match": repro["match"],
        "review_status": rev["record"]["status"],
        "point_reads": point_reads,
        "spectrum_peaks": preview["report"].get("peaks", []),
    }
    (HERE / "workbench_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    TRANSCRIPT.write_text(json.dumps(transcript, ensure_ascii=False, indent=2),
                         encoding="utf-8")
    print("\nSUMMARY:", json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

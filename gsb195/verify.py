#!/usr/bin/env python3
"""Independent read-back and explanation audit for GSB-195-19.

Reads the generated PNGs from fixtures/ (never the generator's in-memory
choices), checks the old supported cells against every candidate frequency
combo, checks the return stage markers against the committed move, and runs
the shared-b explanation filter on the two return first cells.

Writes verdict.json and prints a Chinese-readable summary.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from solve import (  # noqa: E402
    COMBOS, B_VALUES, TOL, WARP_FREQS, WEFT_FREQS, curve_value,
    old_code_sequence, audit_observation, frequencies_remaining,
    overlap_matrix, axis_guarantees, shift_geometry,
)

FIX = HERE / "fixtures"
VERDICT = HERE / "verdict.json"


def load_gray(name: str):
    with Image.open(FIX / name) as im:
        return im.convert("L")


def px(img, x: int, y: int) -> int:
    return int(img.getpixel((x, y)))


def main() -> int:
    old = load_gray("old_scan.png")
    mask = load_gray("support_mask.png")
    ret = load_gray("return_scan.png")
    manifest = json.loads((FIX / "manifest.json").read_text(encoding="utf-8"))
    commit = manifest["commitment"]
    nw, nf = commit["warp_steps"], commit["weft_steps"]

    verdict: dict = {"commitment": commit, "checks": []}

    def check(name: str, ok: bool, detail: dict) -> None:
        verdict["checks"].append({"check": name, "pass": bool(ok), "detail": detail})
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {json.dumps(detail, ensure_ascii=False)}")

    # ---- 1. Old scan cells read from the PNG ----
    warp_read = [px(old, 16 + j, 8) for j in range(16)]
    weft_read = [px(old, 8, 16 + j) for j in range(16)]
    warp_support = [px(mask, 16 + j, 8) >= 128 for j in range(16)]
    weft_support = [px(mask, 8, 16 + j) >= 128 for j in range(16)]
    print("old warp codes (x=16..31,y=8):", warp_read, "all supported:", all(warp_support))
    print("old weft codes (x=8,y=16..31):", weft_read, "all supported:", all(weft_support))
    check("old_cells_all_supported", all(warp_support) and all(weft_support),
          {"warp_supported": sum(warp_support), "weft_supported": sum(weft_support),
           "warp_read": warp_read, "weft_read": weft_read})

    # ---- 2. Keep every combo compatible with SUPPORTED old cells ----
    compatible = []
    combo_pred = {}
    for c in COMBOS:
        pw_seq = old_code_sequence(c.pw)
        pf_seq = old_code_sequence(c.pf)
        # warp cells only where the independent support covers them
        w_match = all(warp_read[j] == pw_seq[j] for j in range(16) if warp_support[j])
        f_match = all(weft_read[j] == pf_seq[j] for j in range(16) if weft_support[j])
        combo_pred[c.tag] = {"warp_pred": pw_seq, "weft_pred": pf_seq,
                             "warp_match": w_match, "weft_match": f_match}
        if w_match and f_match:
            compatible.append({"combo": c.tag,
                               "warp_freq": ("1/16", "3/16")[c.wi],
                               "weft_freq": ("1/20", "1/5")[c.fi]})
    verdict["old_compatible_combos"] = compatible
    verdict["old_predictions"] = combo_pred
    check("old_compatible_combos_all_four_alias_pairs", len(compatible) == 4,
          {"compatible": compatible})

    # ---- 3. Return stage ledger vs adopted positions ----
    m_w = px(ret, 4, 4)   # warp axis steps
    m_f = px(ret, 8, 4)   # weft axis steps
    mw_sup = px(mask, 4, 4) >= 128
    mf_sup = px(mask, 8, 4) >= 128
    print(f"stage markers read: (4,4)={m_w} supported={mw_sup}; (8,4)={m_f} supported={mf_sup}")
    ledger_ok = (m_w == nw and m_f == nf and mw_sup and mf_sup)
    check("stage_ledger_matches_adopted_shift", ledger_ok,
          {"read_warp_steps": m_w, "adopted_warp_steps": nw,
           "read_weft_steps": m_f, "adopted_weft_steps": nf,
           "marker_supported": [mw_sup, mf_sup]})
    if not ledger_ok:
        verdict["disposition"] = "RETURN_REJECTED"
        VERDICT.write_text(json.dumps(verdict, ensure_ascii=False, indent=2), encoding="utf-8")
        print("\n>>> 台位与采用台位不符：退件。")
        return 2

    # ---- 4. Return first-cell real codes ----
    cw = px(ret, 16, 8)   # warp first guide cell
    cf = px(ret, 8, 16)   # weft first guide cell
    cw_sup = px(mask, 16, 8) >= 128
    cf_sup = px(mask, 8, 16) >= 128
    print(f"return first cells: warp (16,8)={cw} supported={cw_sup}; weft (8,16)={cf} supported={cf_sup}")
    check("return_first_cells_present_and_supported", cw_sup and cf_sup,
          {"cw_warp": cw, "cf_weft": cf, "supported": [cw_sup, cf_sup]})

    # ---- 5. Shared-b explanation audit against the SAME candidate set ----
    expl = audit_observation(nw, nf, cw, cf)
    remain = frequencies_remaining(expl)
    verdict["return_audit"] = {"cw": cw, "cf": cf, "nw": nw, "nf": nf,
                               "explanations": expl, "remaining": remain}
    print("\nremaining explanations (integer b in -6..6, |resid|<=10):")
    for e in expl:
        print(f"  {e['combo']} b={e['b']:>3}  r_w={e['residual_warp']:>7.3f} r_f={e['residual_weft']:>7.3f}")
    print("remaining:", json.dumps(remain, ensure_ascii=False))

    # Real-b sensitivity (b any real in [-6,6]) via exact interval test.
    g = shift_geometry(nw, nf)
    real_b = []
    for c in COMBOS:
        gw, gf = g["gw"][c.wi], g["gf"][c.fi]
        lo = max(-6.0, cw - gw - TOL, cf - gf - TOL)
        hi = min(6.0, cw - gw + TOL, cf - gf + TOL)
        if lo <= hi + 1e-9:
            real_b.append({"combo": c.tag, "b_interval": [round(lo, 4), round(hi, 4)]})
    real_remain = sorted({e["combo"] for e in real_b})
    verdict["return_audit_real_b"] = {"feasible": real_b, "combos": real_remain}
    print("real-b feasible combos:", real_remain)

    # ---- 6. Signing decision per axis (protocol rule) ----
    sign_warp = remain["unique_warp"] and cw_sup
    sign_weft = remain["unique_weft"] and cf_sup
    verdict["signoff"] = {
        "warp": "SIGN" if sign_warp else "PENDING",
        "weft": "SIGN" if sign_weft else "PENDING",
        "warp_remaining_freqs": remain["warp_freqs"],
        "weft_remaining_freqs": remain["weft_freqs"],
        "shared_b_values": remain["b_values"],
        "rule": "sign an axis only with its own real read and one identical frequency in all remaining explanations",
    }
    print("\nSIGNOFF:", json.dumps(verdict["signoff"], ensure_ascii=False))

    # ---- 7. Universal guarantee re-confirmation for the adopted shift ----
    mat = overlap_matrix(nw, nf)
    guar = axis_guarantees(mat)
    verdict["adopted_shift_guarantee"] = {"matrix": mat, **guar}
    print("adopted shift guarantee:", json.dumps({k: v for k, v in guar.items()
                                                  if k.endswith("guaranteed")}, ensure_ascii=False))

    # Full-lattice tally for the adopted shift (integer-b model): for every
    # reachable code pair, count how many frequencies remain per axis.
    tally = {"obs": 0, "weft_unique": 0, "warp_unique": 0, "both_unique": 0}
    for cwi in range(0, 256):
        for cfi in range(0, 256):
            ex = audit_observation(nw, nf, cwi, cfi)
            if not ex:
                continue
            tally["obs"] += 1
            r = frequencies_remaining(ex)
            tally["weft_unique"] += int(r["unique_weft"])
            tally["warp_unique"] += int(r["unique_warp"])
            tally["both_unique"] += int(r["unique_warp"] and r["unique_weft"])
    verdict["full_lattice_tally"] = tally
    print("full-lattice tally over all reachable (cw,cf):", tally)

    disposition = "SIGN_WEFT_ONLY" if (sign_weft and not sign_warp) else \
                  "SIGN_BOTH" if (sign_warp and sign_weft) else \
                  "PENDING_BOTH" if (not sign_warp and not sign_weft) else "SIGN_WARP_ONLY"
    verdict["disposition"] = disposition
    VERDICT.write_text(json.dumps(verdict, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n>>> disposition = {disposition}; wrote {VERDICT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""GSB solo 195_19 — dual guide-yarn shift design and explanation audit.

Model (from the task card):
  * old scan, unshifted: sample j=0..15 sits at stage coordinate s=4j.
    old integer code c_j = round_half_up(128 + 64 cos(2*pi*f*s)).
  * warp candidates f_w in {1/16, 3/16} cycles/stage-cell (image +x strip).
  * weft candidates f_f in {1/20, 1/5} cycles/stage-cell (image +y strip).
  * planned move: Nw, Nf nonnegative integer hundredths of a stage cell,
    Nw + Nf <= 100.  Rescan first cells are read at s_w = 0.01*Nw and
    s_f = 0.01*Nf (curve is even in s, direction sign is immaterial).
  * return compliance for each first cell:
        r_a = c_a - G(f_a, s_a) - b,   r_a in [-10, 10]
    with one shared integer grey offset b in [-6, 6].

An explanation is a combo e=(pw,pf) plus b.  For a fixed shift the set of
integer code pairs (cw,cf) reachable under combo e is region R_e.  Two combos
are confusable for *some* compliant return iff R_e intersects R_e'.  The
intersection test below is exact on the integer code lattice and keeps the
shared-b constraint inside each explanation.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, asdict
from pathlib import Path

OUT = Path(__file__).resolve().parent

WARP_FREQS = (1.0 / 16.0, 3.0 / 16.0)
WEFT_FREQS = (1.0 / 20.0, 1.0 / 5.0)
B_VALUES = tuple(range(-6, 7))
TOL = 10.0
MAX_STEPS_TOTAL = 100
STEPS_PER_CELL = 100  # 0.01 stage cell per step


def curve_value(f: float, s: float) -> float:
    return 128.0 + 64.0 * math.cos(2.0 * math.pi * f * s)


def round_half_up(x: float) -> int:
    """四舍五入 for positive code values."""
    return int(math.floor(x + 0.5))


def old_code_sequence(f: float, n: int = 16) -> list[int]:
    return [round_half_up(curve_value(f, 4.0 * j)) for j in range(n)]


@dataclass(frozen=True)
class Combo:
    wi: int  # warp candidate index 0 -> 1/16, 1 -> 3/16
    fi: int  # weft candidate index 0 -> 1/20, 1 -> 1/5

    @property
    def pw(self) -> float:
        return WARP_FREQS[self.wi]

    @property
    def pf(self) -> float:
        return WEFT_FREQS[self.fi]

    @property
    def tag(self) -> str:
        return f"W{self.wi + 1}/F{self.fi + 1}"

    def label(self) -> str:
        w = ("1/16", "3/16")[self.wi]
        f = ("1/20", "1/5")[self.fi]
        return f"经 {w} · 纬 {f}"


COMBOS = [Combo(wi, fi) for wi in range(2) for fi in range(2)]
# index layout: 0=(w0,f0) 1=(w0,f1) 2=(w1,f0) 3=(w1,f1)


def integer_interval(center: float, half: float) -> tuple[int, int]:
    """Integer c with |c-center| <= half, returned as inclusive bounds."""
    lo = math.ceil(center - half - 1e-12)
    hi = math.floor(center + half + 1e-12)
    return lo, hi


def regions_intersect(gw_e: float, gf_e: float, gw_p: float, gf_p: float) -> bool:
    """Do R_e and R_p share an integer (cw,cf) observation?

    Iterates the shared offset b of each explanation independently; the
    within-explanation b is shared by the two axes.
    """
    for b_e in B_VALUES:
        cw_e = integer_interval(gw_e + b_e, TOL)
        cf_e = integer_interval(gf_e + b_e, TOL)
        for b_p in B_VALUES:
            cw_p = integer_interval(gw_p + b_p, TOL)
            cf_p = integer_interval(gf_p + b_p, TOL)
            if max(cw_e[0], cw_p[0]) <= min(cw_e[1], cw_p[1]) and \
               max(cf_e[0], cf_p[0]) <= min(cf_e[1], cf_p[1]):
                return True
    return False


def shift_geometry(nw: int, nf: int) -> dict:
    sw = nw / STEPS_PER_CELL
    sf = nf / STEPS_PER_CELL
    gw = [curve_value(f, sw) for f in WARP_FREQS]
    gf = [curve_value(f, sf) for f in WEFT_FREQS]
    geom = {}
    for c in COMBOS:
        geom[c.tag] = (gw[c.wi], gf[c.fi])
    return {"sw": sw, "sf": sf, "gw": gw, "gf": gf, "combo": geom}


def overlap_matrix(nw: int, nf: int) -> list[list[bool]]:
    g = shift_geometry(nw, nf)
    vals = [(g["gw"][c.wi], g["gf"][c.fi]) for c in COMBOS]
    mat = [[False] * 4 for _ in range(4)]
    for i in range(4):
        mat[i][i] = True
        for j in range(i + 1, 4):
            hit = regions_intersect(vals[i][0], vals[i][1], vals[j][0], vals[j][1])
            mat[i][j] = mat[j][i] = hit
    return mat


def axis_guarantees(mat: list[list[bool]]) -> dict:
    """Which axes are uniquely determined for EVERY reachable observation."""
    warp_bad_pairs = []
    weft_bad_pairs = []
    for i in range(4):
        for j in range(i + 1, 4):
            if not mat[i][j]:
                continue
            ci, cj = COMBOS[i], COMBOS[j]
            if ci.wi != cj.wi:
                warp_bad_pairs.append((ci.tag, cj.tag))
            if ci.fi != cj.fi:
                weft_bad_pairs.append((ci.tag, cj.tag))
    both = not warp_bad_pairs and not weft_bad_pairs
    warp_ok = not warp_bad_pairs
    weft_ok = not weft_bad_pairs
    return {
        "both_guaranteed": both,
        "warp_guaranteed": warp_ok,
        "weft_guaranteed": weft_ok,
        "warp_confusions": warp_bad_pairs,
        "weft_confusions": weft_bad_pairs,
    }


def audit_observation(nw: int, nf: int, cw: int, cf: int,
                      b_values=B_VALUES, tol: float = TOL) -> list[dict]:
    """Exact explanation filter for one concrete return read."""
    g = shift_geometry(nw, nf)
    explanations = []
    for c in COMBOS:
        gw, gf = g["gw"][c.wi], g["gf"][c.fi]
        for b in b_values:
            rw = cw - gw - b
            rf = cf - gf - b
            if -tol - 1e-9 <= rw <= tol + 1e-9 and -tol - 1e-9 <= rf <= tol + 1e-9:
                explanations.append({
                    "combo": c.tag,
                    "warp_freq": ("1/16", "3/16")[c.wi],
                    "weft_freq": ("1/20", "1/5")[c.fi],
                    "b": b,
                    "gw": round(gw, 6), "gf": round(gf, 6),
                    "residual_warp": round(rw, 6),
                    "residual_weft": round(rf, 6),
                })
    return explanations


def frequencies_remaining(explanations: list[dict]) -> dict:
    return {
        "warp_freqs": sorted({e["warp_freq"] for e in explanations}),
        "weft_freqs": sorted({e["weft_freq"] for e in explanations}),
        "b_values": sorted({e["b"] for e in explanations}),
        "combos": sorted({e["combo"] for e in explanations}),
        "unique_warp": len({e["warp_freq"] for e in explanations}) == 1,
        "unique_weft": len({e["weft_freq"] for e in explanations}) == 1,
    }


def main() -> None:
    report: dict = {"old_sequences": {}, "shifts": []}

    # --- old scan compatibility (unshifted s=4j) ---
    for name, freqs in (("warp", WARP_FREQS), ("weft", WEFT_FREQS)):
        seqs = {}
        for f in freqs:
            seqs[str(f)] = old_code_sequence(f)
        report["old_sequences"][name] = seqs
        print(f"[old] {name}:")
        for f, seq in seqs.items():
            print(f"   f={f!s:>6}  codes={seq}")
    w0 = old_code_sequence(WARP_FREQS[0])
    w1 = old_code_sequence(WARP_FREQS[1])
    f0 = old_code_sequence(WEFT_FREQS[0])
    f1 = old_code_sequence(WEFT_FREQS[1])
    print(f"[old] warp alias-equivalent at 4j: {w0 == w1}")
    print(f"[old] weft alias-equivalent at 4j: {f0 == f1}")
    print("[old] compatible combos from supported 16 cells: "
          + ", ".join(c.label() for c in COMBOS))

    # --- exhaustive shift design ---
    both_shifts, warp_only_shifts, weft_only_shifts, neither = [], [], [], []
    best_margin = []
    for nw in range(MAX_STEPS_TOTAL + 1):
        for nf in range(MAX_STEPS_TOTAL + 1 - nw):
            mat = overlap_matrix(nw, nf)
            guar = axis_guarantees(mat)
            row = {"nw": nw, "nf": nf, "sw": nw / 100, "sf": nf / 100,
                   "matrix": mat, **{k: v for k, v in guar.items()
                                     if k in ("both_guaranteed", "warp_guaranteed",
                                               "weft_guaranteed")}}
            if guar["both_guaranteed"]:
                both_shifts.append(row)
            elif guar["warp_guaranteed"]:
                warp_only_shifts.append(row)
            elif guar["weft_guaranteed"]:
                weft_only_shifts.append(row)
            else:
                neither.append(row)

    print(f"\n[design] legal shifts={sum(1 for _ in range(101) for _ in range(101))}")
    print(f"[design] both-axis guaranteed shifts: {len(both_shifts)}")
    print(f"[design] warp-only guaranteed shifts: {len(warp_only_shifts)}")
    print(f"[design] weft-only guaranteed shifts: {len(weft_only_shifts)}")
    print(f"[design] neither axis guaranteed: {len(neither)}")

    def show(title, rows, limit=12):
        print(f"\n== {title} (showing up to {limit}) ==")
        for r in rows[:limit]:
            print(f"  Nw={r['nw']:3d} Nf={r['nf']:3d}  "
                  f"dw={r['nw']/100:.2f} df={r['nf']/100:.2f}  "
                  f"overlap={r['matrix']}")

    # Rank both-guaranteed shifts by a separation margin: min pair D distance
    # and by max overlap slack. Compute a clean margin score = min over
    # region pairs of the exact integer interval gap (in code units) between
    # best-separated b choices... simpler: report min |D_e-D_p| and the
    # exact intersection existence already encoded.
    def d_values(nw, nf):
        g = shift_geometry(nw, nf)
        return [g["gw"][c.wi] - g["gf"][c.fi] for c in COMBOS]

    if both_shifts:
        scored = []
        for r in both_shifts:
            d = d_values(r["nw"], r["nf"])
            mind = min(abs(d[i] - d[j]) for i in range(4) for j in range(i + 1, 4))
            # also single-axis curve gaps
            g = shift_geometry(r["nw"], r["nf"])
            aw = abs(g["gw"][0] - g["gw"][1])
            cf_gap = abs(g["gf"][0] - g["gf"][1])
            scored.append((mind, min(aw, cf_gap), r["nw"] + r["nf"], r))
        scored.sort(key=lambda t: (-t[0], -t[1], t[2], t[3]["nw"]))
        print("\n[design] top both-guaranteed by min D separation:")
        for mind, amin, total, r in scored[:15]:
            d = d_values(r["nw"], r["nf"])
            print(f"  Nw={r['nw']:3d} Nf={r['nf']:3d} total={total:3d} "
                  f"min|Dpair|={mind:8.3f} min(A,C)={amin:7.3f} D={[round(x,2) for x in d]}")
        report["best_both"] = [
            {"nw": r["nw"], "nf": r["nf"], "min_d_pair": mind, "min_axis_gap": amin}
            for mind, amin, total, r in scored[:20]
        ]
        report["both_count"] = len(both_shifts)
        report["both_examples"] = [
            {"nw": r["nw"], "nf": r["nf"]} for r in both_shifts[:20]
        ]
    else:
        report["both_count"] = 0

    # For the "protect one axis" choice, rank warp-only and weft-only shifts
    # by the relevant axis curve gap and by budget used.
    def rank_axis(rows, axis):
        out = []
        for r in rows:
            g = shift_geometry(r["nw"], r["nf"])
            gap = abs(g["gw"][0] - g["gw"][1]) if axis == "warp" else abs(g["gf"][0] - g["gf"][1])
            out.append((gap, r["nw"] + r["nf"], r))
        out.sort(key=lambda t: (-t[0], t[1], t[2]["nw"]))
        return out

    if warp_only_shifts:
        rw = rank_axis(warp_only_shifts, "warp")
        print("\n[design] best WARP-protecting shifts (warp candidate gap A):")
        for gap, total, r in rw[:15]:
            print(f"  Nw={r['nw']:3d} Nf={r['nf']:3d} total={total:3d} A_warp={gap:7.3f} matrix={r['matrix']}")
        report["best_warp_only"] = [
            {"nw": r["nw"], "nf": r["nf"], "warp_gap": gap} for gap, total, r in rw[:20]
        ]
    if weft_only_shifts:
        rf = rank_axis(weft_only_shifts, "weft")
        print("\n[design] best WEFT-protecting shifts (weft candidate gap C):")
        for gap, total, r in rf[:15]:
            print(f"  Nw={r['nw']:3d} Nf={r['nf']:3d} total={total:3d} C_weft={gap:7.3f} matrix={r['matrix']}")
        report["best_weft_only"] = [
            {"nw": r["nw"], "nf": r["nf"], "weft_gap": gap} for gap, total, r in rf[:20]
        ]

    # Break down, for a few candidate shifts, the exact confusable pairs and
    # the concrete explanation audit for a rounded clean return under a chosen
    # truth combo + b.
    candidates = []
    if both_shifts:
        best = max(both_shifts, key=lambda r: (
            min(abs(d_values(r["nw"], r["nf"])[i] - d_values(r["nw"], r["nf"])[j])
                for i in range(4) for j in range(i + 1, 4)),
            r["nw"] + r["nf"]))
        candidates.append(("both-best-margin", best["nw"], best["nf"]))
    if warp_only_shifts:
        top = rank_axis(warp_only_shifts, "warp")[0][2]
        candidates.append(("warp-protect-best-gap", top["nw"], top["nf"]))
    if weft_only_shifts:
        top = rank_axis(weft_only_shifts, "weft")[0][2]
        candidates.append(("weft-protect-best-gap", top["nw"], top["nf"]))

    report["candidate_audits"] = []
    for name, nw, nf in candidates:
        mat = overlap_matrix(nw, nf)
        guar = axis_guarantees(mat)
        print(f"\n[candidate] {name}: Nw={nw} Nf={nf} guar={guar}")
        g = shift_geometry(nw, nf)
        print(f"   Gw(1/16)={g['gw'][0]:.4f} Gw(3/16)={g['gw'][1]:.4f} "
              f"gapA={abs(g['gw'][0]-g['gw'][1]):.4f}")
        print(f"   Gf(1/20)={g['gf'][0]:.4f} Gf(1/5)={g['gf'][1]:.4f} "
              f"gapC={abs(g['gf'][0]-g['gf'][1]):.4f}")
        entry = {"name": name, "nw": nw, "nf": nf, "guarantee": {
                    k: v for k, v in guar.items()},
                 "gw": g["gw"], "gf": g["gf"], "matrix": mat}
        report["candidate_audits"].append(entry)

    (OUT / "analysis_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"\n[saved] {OUT / 'analysis_report.json'}")


if __name__ == "__main__":
    main()

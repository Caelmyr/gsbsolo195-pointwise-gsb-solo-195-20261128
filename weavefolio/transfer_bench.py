"""Flat-bed transfer (横机移圈) proofing bench.

Plans and verifies racked xfer-only knitout for a seven-loop coloured cuff piece.
The machine parks at four rack stops in order (0, +2, -1, 0); transfers happen
only while parked, one loop at a time onto the directly facing empty needle.
Each pair of adjacent loops is joined by an old yarn segment whose allowed
horizontal span comes from the measured gauge card.
"""
from io import BytesIO
from itertools import permutations
import re

import numpy as np
from PIL import Image, UnidentifiedImageError

from .values import InputError

RACK_STOPS = (0, 2, -1, 0)
NEEDLE_MIN, NEEDLE_MAX = -1, 7
LOOP_COUNT = 7
LOOP_NEEDLES = range(LOOP_COUNT)          # front needles f0..f6
KNITOUT_HEADER = ";!knitout-2"
NEEDLE_RE = re.compile(r"^([fb])(-?\d+)$")

# Measured card geometry (pixels), fixed by the cuff proofing card.
LOOP_ROW_Y, LOOP_STEP_X, LOOP_X0 = 10, 10, 10
GAUGE_ROW_Y, GAUGE_STEP_X, GAUGE_X0, DOT_SPACING = 25, 10, 10, 3
CHIP_ROW_Y, CHIP_STEP_X, CHIP_X0 = 38, 10, 10
CARD_WIDTH, CARD_HEIGHT = 90, 52

# Minimum-flip excursions. A loop that leaves the front bed at stop a and
# returns at stop b (r_b - r_a = net displacement) travels with the back bed
# while away; the rack differences (+2, -3, +1) give the unique shortest
# transfer pattern for each displacement. +3 needs two separate excursions.
EXCURSION = {
    0: (),
    2: (0, 1),
    -1: (0, 2),
    -3: (1, 2),
    -2: (1, 3),
    1: (2, 3),
    3: (0, 1, 2, 3),
}


# ---------------------------------------------------------------- card reading

def _open_card(raw):
    try:
        image = Image.open(BytesIO(raw))
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise InputError("The transfer proofing card cannot be decoded.") from exc
    if getattr(image, "n_frames", 1) != 1:
        raise InputError("Use a single-frame PNG proofing card.")
    rgb = np.asarray(image.convert("RGB"), dtype=np.int16)
    if rgb.shape[0] < CARD_HEIGHT or rgb.shape[1] < CARD_WIDTH:
        raise InputError(f"The proofing card must cover at least {CARD_WIDTH} x {CARD_HEIGHT} pixels.")
    return rgb


def _sample(rgb, x, y, radius=1):
    patch = rgb[max(0, y - radius):y + radius + 1, max(0, x - radius):x + radius + 1]
    return tuple(int(v) for v in patch.reshape(-1, 3).mean(axis=0).round())


def _is_dark(rgb, x, y):
    point = rgb[y, x]
    return int(point[0]) < 90 and int(point[1]) < 90 and int(point[2]) < 90


def read_proofing_card(raw):
    """Extract loop colours, segment gauge capacities and the two colour chips."""
    rgb = _open_card(raw)
    loop_colours = [_sample(rgb, LOOP_X0 + i * LOOP_STEP_X, LOOP_ROW_Y) for i in LOOP_NEEDLES]
    if len(set(loop_colours)) != LOOP_COUNT:
        raise InputError("The seven loop marks on row y=10 must each be a distinct colour.")
    capacities = []
    for segment in range(LOOP_COUNT - 1):
        origin = GAUGE_X0 + segment * GAUGE_STEP_X
        dots = 0
        x = origin
        while x < rgb.shape[1] and x <= origin + GAUGE_STEP_X:
            if GAUGE_ROW_Y < rgb.shape[0] and _is_dark(rgb, x, GAUGE_ROW_Y):
                dots += 1
            x += DOT_SPACING
        # the origin dot is shared; the number of allowed grid steps is dots - 1
        capacities.append(max(0, dots - 1))
    chip_colours = [
        (_sample(rgb, CHIP_X0 + i * CHIP_STEP_X, CHIP_ROW_Y),
         _sample(rgb, CHIP_X0 + i * CHIP_STEP_X + 3, CHIP_ROW_Y))
        for i in LOOP_NEEDLES
    ]
    colour_to_loop = {colour: loop for loop, colour in enumerate(loop_colours)}
    chips = []
    unmatched = []
    for needle, pair in enumerate(chip_colours):
        wanted = []
        for colour in pair:
            loop = colour_to_loop.get(colour)
            if loop is None:
                unmatched.append({"needle": needle, "colour": list(colour)})
            else:
                wanted.append(loop)
        chips.append({"needle": needle, "wanted_loops": wanted, "colours": [list(c) for c in pair]})
    return {
        "loop_colours": [list(colour) for colour in loop_colours],
        "capacities": capacities,
        "chips": chips,
        "unmatched_colours": unmatched,
    }


def sample_card_image():
    """Render the standard seven-loop proofing card for the bench demo."""
    rgb = np.full((CARD_HEIGHT, CARD_WIDTH, 3), [238, 235, 226], dtype=np.uint8)
    palette = [
        (204, 63, 63), (224, 148, 48), (228, 205, 67), (86, 168, 87),
        (74, 132, 204), (96, 84, 176), (176, 92, 168),
    ]
    for i, colour in enumerate(palette):
        x = LOOP_X0 + i * LOOP_STEP_X
        rgb[LOOP_ROW_Y - 2:LOOP_ROW_Y + 3, x - 2:x + 3] = colour
        origin = GAUGE_X0 + i * GAUGE_STEP_X
        for dot in range(4):                       # four dots -> capacity 3 grid steps
            xx = origin + dot * DOT_SPACING
            if xx < CARD_WIDTH:
                rgb[GAUGE_ROW_Y, xx] = (20, 20, 20)
    # chips: needle 2 wants loop 6, needle 4 also wants loop 6 (the trade-off pair)
    chip_wants = {2: (6, 0), 4: (6, 1)}
    for i in LOOP_NEEDLES:
        x = CHIP_X0 + i * CHIP_STEP_X
        left_loop, right_loop = chip_wants.get(i, (i, (i + 1) % LOOP_COUNT))
        rgb[CHIP_ROW_Y - 1:CHIP_ROW_Y + 2, x - 1:x + 2] = palette[left_loop]
        rgb[CHIP_ROW_Y - 1:CHIP_ROW_Y + 2, x + 2:x + 5] = palette[right_loop]
    out = BytesIO()
    Image.fromarray(rgb).save(out, format="PNG")
    return out.getvalue()


# ------------------------------------------------------------------ trajectories

def _facing(needle, rack, bed):
    return needle - rack if bed == "f" else needle + rack


def _absolute(bed, needle, rack):
    return needle + rack if bed == "b" else needle


def _excursion_states(initial_needle, flip_stops):
    states = []
    bed, needle = "f", initial_needle
    for stop, rack in enumerate(RACK_STOPS):
        if stop in flip_stops:
            if bed == "f":
                bed, needle = "b", needle - rack
            else:
                bed, needle = "f", needle + rack
        states.append((bed, needle))
    return states


def _permutation_feasible(perm, capacities):
    trajectories = []
    for loop, final_needle in enumerate(perm):
        delta = final_needle - loop
        if delta not in EXCURSION:
            return None
        traj = _excursion_states(loop, EXCURSION[delta])
        if any(not NEEDLE_MIN <= needle <= NEEDLE_MAX for _bed, needle in traj):
            return None
        trajectories.append(traj)
    for stop in range(len(RACK_STOPS)):
        occupied = set()
        front_to_back, back_to_front = set(), set()
        for loop, traj in enumerate(trajectories):
            slot = traj[stop]
            if slot in occupied:                       # end-of-stop stacking
                return None
            occupied.add(slot)
            previous = ("f", loop) if stop == 0 else traj[stop - 1]
            if previous[0] != slot[0]:
                if slot[0] == "b":
                    front_to_back.add((previous, slot))
                else:
                    back_to_front.add((previous, slot))
        # opposing transfers across the same edge would collide mid-stop
        back_sources = {source for source, _dst in back_to_front}
        front_sources = {source for source, _dst in front_to_back}
        for source, dst in front_to_back:
            if dst in back_sources:
                return None
        for source, dst in back_to_front:
            if dst in front_sources:
                return None
    for stop, rack in enumerate(RACK_STOPS):
        xs = [_absolute(bed, needle, rack) for bed, needle in (traj[stop] for traj in trajectories)]
        for segment, capacity in enumerate(capacities):
            if abs(xs[segment + 1] - xs[segment]) > capacity:
                return None
    return trajectories


def _move_count(perm):
    return sum(len(EXCURSION[final_needle - loop]) for loop, final_needle in enumerate(perm))


def _honour(perm, chip_targets):
    order = [None] * LOOP_COUNT
    for loop, final_needle in enumerate(perm):
        order[final_needle] = loop
    honoured = [needle for needle, wanted in chip_targets.items() if order[needle] in wanted]
    return len(honoured), tuple(order), honoured


def plan_transfers(capacities, chip_targets):
    """chip_targets: list per front needle of loop ids that satisfy a chip there."""
    if len(capacities) != LOOP_COUNT - 1 or any(c < 0 for c in capacities):
        raise InputError("Six non-negative segment gauge capacities are required.")
    targets = {needle: set(wanted) for needle, wanted in enumerate(chip_targets) if wanted}
    best = None
    for perm in permutations(range(LOOP_COUNT)):
        if any(abs(perm[loop] - loop) > 3 for loop in range(LOOP_COUNT)):
            continue
        trajectories = _permutation_feasible(perm, capacities)
        if trajectories is None:
            continue
        honoured, order, honoured_needles = _honour(perm, targets)
        moves = _move_count(perm)
        key = (-honoured, moves, order)
        if best is None or key < best[0]:
            best = (key, perm, trajectories, honoured, moves, order, honoured_needles)
    if best is None:
        return None
    _key, perm, trajectories, honoured, moves, order, honoured_needles = best
    return {
        "permutation": list(perm),
        "trajectories": [[list(slot) for slot in traj] for traj in trajectories],
        "transfer_count": moves,
        "final_order": list(order),
        "honoured_count": honoured,
        "honoured_needles": honoured_needles,
    }


def knitout_for_plan(plan):
    lines = [KNITOUT_HEADER]
    for stop, rack in enumerate(RACK_STOPS):
        lines.append("rack 0" if rack == 0 else f"rack {rack:+d}")
        for loop, traj in enumerate(plan["trajectories"]):
            bed, needle = traj[stop]
            previous = ["f", loop] if stop == 0 else traj[stop - 1]
            if previous[0] != bed:
                lines.append(f"xfer {previous[0]}{previous[1]} {bed}{needle}")
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ verification

def _fail(step, message, segment=None):
    result = {"safe": False, "step": step, "error": message}
    if segment is not None:
        result["segment"] = segment
    return result


def _parse_needle(token):
    match = NEEDLE_RE.match(token)
    if not match:
        raise ValueError(f"bad needle {token!r}")
    bed, needle = match.groups()
    needle = int(needle)
    if not NEEDLE_MIN <= needle <= NEEDLE_MAX:
        raise ValueError(f"needle {token} is outside f/b -1..7")
    return bed, needle


def _segments_ok(state, rack, capacities):
    positions = [_absolute(bed, needle, rack) for bed, needle in state]
    for segment, capacity in enumerate(capacities):
        if abs(positions[segment + 1] - positions[segment]) > capacity:
            return False, segment
    return True, None


def verify_knitout(text, capacities, chip_targets):
    if not isinstance(text, str) or not text.strip():
        return _fail(0, "The file is empty.")
    lines = text.splitlines()
    if lines[0].strip() != KNITOUT_HEADER:
        return _fail(0, f"The first line must be exactly {KNITOUT_HEADER}.")
    if len(capacities) != LOOP_COUNT - 1:
        raise InputError("Six non-negative segment gauge capacities are required.")
    targets = {needle: set(wanted) for needle, wanted in enumerate(chip_targets) if wanted}
    rack_index, rack = 0, 0
    state = [["f", needle] for needle in LOOP_NEEDLES]
    events, step = [], 0
    for raw in lines[1:]:
        line = raw.split(";", 1)[0].strip()
        if not line:
            continue
        parts = line.split()
        op, args = parts[0], parts[1:]
        step += 1
        if op == "rack":
            if len(args) != 1:
                return _fail(step, "rack takes exactly one integer argument.")
            try:
                value = int(args[0])
            except ValueError:
                return _fail(step, f"rack value {args[0]!r} is not an integer.")
            if value == RACK_STOPS[rack_index]:
                ok, bad = _segments_ok(state, rack, capacities)
                if not ok:
                    return _fail(step, "A redundant rack declaration leaves old yarn over-stretched.", bad)
                events.append({"step": step, "rack": rack, "declared": value})
                continue
            next_index = rack_index + 1
            if next_index >= len(RACK_STOPS) or value != RACK_STOPS[next_index]:
                expected = ",".join(f"{r:+d}" for r in RACK_STOPS).replace("+0", "0")
                return _fail(step, f"rack {value} breaks the required stop schedule {expected}.")
            rack_index, rack = next_index, value
            ok, bad = _segments_ok(state, rack, capacities)
            if not ok:
                return _fail(step, f"Racking to {value:+d} over-stretches old yarn segment {bad} "
                                   f"(between loops {bad} and {bad + 1}; measured limit "
                                   f"{capacities[bad]} grid steps).", bad)
            events.append({"step": step, "rack": rack, "declared": value})
        elif op == "xfer":
            if len(args) != 2:
                return _fail(step, "xfer takes exactly two needle arguments.")
            try:
                src_bed, src_needle = _parse_needle(args[0])
                dst_bed, dst_needle = _parse_needle(args[1])
            except ValueError as exc:
                return _fail(step, str(exc))
            if dst_bed == src_bed:
                return _fail(step, f"xfer {args[0]} -> {args[1]} must cross to the opposite bed.")
            facing = _facing(src_needle, rack, src_bed)
            if facing != dst_needle:
                return _fail(step, f"xfer {args[0]} -> {args[1]} is not directly facing at rack "
                                   f"{rack:+d}; the facing needle is {dst_bed}{facing}.")
            holder = next((loop for loop, slot in enumerate(state) if slot == [src_bed, src_needle]), None)
            if holder is None:
                return _fail(step, f"xfer source {args[0]} carries no live loop.")
            if any(slot == [dst_bed, dst_needle] for slot in state):
                return _fail(step, f"xfer destination {args[1]} already holds a loop; stacking is forbidden.")
            state[holder] = [dst_bed, dst_needle]
            ok, bad = _segments_ok(state, rack, capacities)
            if not ok:
                return _fail(step, f"The transfer over-stretches old yarn segment {bad} (between loops "
                                   f"{bad} and {bad + 1}; measured limit {capacities[bad]} grid steps).", bad)
            events.append({"step": step, "rack": rack, "loop": holder,
                           "xfer": [args[0], args[1]]})
        else:
            return _fail(step, f"Unsupported opcode {op!r}; the bench accepts only rack and xfer segments.")
    if rack_index != len(RACK_STOPS) - 1:
        return _fail(step, "The file ends before the full rack schedule 0,+2,-1,0 has run.")
    if not (all(bed == "f" and 0 <= needle < LOOP_COUNT for bed, needle in state)
            and len({needle for _bed, needle in state}) == LOOP_COUNT):
        return _fail(step, "The final layout is not seven loops on f0..f6, one loop per needle.")
    order = [None] * LOOP_COUNT
    for loop, (_bed, needle) in enumerate(state):
        order[needle] = loop
    honoured = [needle for needle, wanted in targets.items() if order[needle] in wanted]
    return {
        "safe": True,
        "step": step,
        "events": events,
        "final_order": order,
        "honoured_needles": honoured,
        "honoured_count": len(honoured),
        "chip_total": len(targets),
    }

"""B3 three-strand braid bookkeeping for the sample-copy workbench.

The three ropes are named by their top colours: 0 = red, 1 = blue, 2 = beige.
A braid step is an adjacent crossing of positions (1,2) or (2,3).  Positive
steps mean the left strand crosses over to the right; negative steps move the
right strand over to the left.  Braid equivalence is decided with the faithful
integer representation of B3 inside SL(2,Z), so two words describe the same
fixed-end braid exactly when their products coincide.  No floating point is
used anywhere in this module.
"""

from .values import InputError


# Generator matrices: s1 s2 s1 == s2 s1 s2 and each inverse cancels exactly.
GENERATORS = {
    "s1": ((1, 1), (0, 1)),
    "s1-": ((1, -1), (0, 1)),
    "s2": ((1, 0), (-1, 1)),
    "s2-": ((1, 0), (1, 1)),
}
IDENTITY = ((1, 0), (0, 1))
# All options for a row whose evidence is hidden by a clamp.
ROW_OPTIONS = ("none", "s1", "s1-", "s2", "s2-")
COLOUR_NAMES = ("red", "blue", "beige")
MAX_UNKNOWN_ROWS = 5
MAX_PLAN_STATES = 200000


def mat_mul(left, right):
    return (
        (
            left[0][0] * right[0][0] + left[0][1] * right[1][0],
            left[0][0] * right[0][1] + left[0][1] * right[1][1],
        ),
        (
            left[1][0] * right[0][0] + left[1][1] * right[1][0],
            left[1][0] * right[0][1] + left[1][1] * right[1][1],
        ),
    )


def matrix_key(matrix):
    return (int(matrix[0][0]), int(matrix[0][1]), int(matrix[1][0]), int(matrix[1][1]))


def word_matrix(word):
    matrix = IDENTITY
    for step in word:
        matrix = mat_mul(matrix, GENERATORS[step])
    return matrix


def step_slot(step):
    """Which adjacent pair crosses: slot 0 = positions (1,2), slot 1 = (2,3)."""
    if step in ("s1", "s1-"):
        return 0
    if step in ("s2", "s2-"):
        return 1
    raise InputError("A braid step must use one adjacent pair of strands.")


def step_sign(step):
    return 1 if step in ("s1", "s2") else -1


def apply_step(arrangement, step):
    """Return (new arrangement, colour index of the strand lying on top)."""
    current = list(arrangement)
    if step == "s1":
        over = current[0]
        current[0], current[1] = current[1], current[0]
    elif step == "s1-":
        over = current[1]
        current[0], current[1] = current[1], current[0]
    elif step == "s2":
        over = current[1]
        current[1], current[2] = current[2], current[1]
    elif step == "s2-":
        over = current[2]
        current[1], current[2] = current[2], current[1]
    else:
        raise InputError("A braid step must be s1, s1-, s2 or s2-.")
    return tuple(current), over


def trace_word(word):
    """Follow the top colours and record the over-strand colour at each step."""
    arrangement = (0, 1, 2)
    over_colours = []
    for step in word:
        arrangement, over = apply_step(arrangement, step)
        over_colours.append(over)
    return arrangement, over_colours


def bottom_permutation(word):
    arrangement, _ = trace_word(word)
    return arrangement


def step_payload(step):
    return {
        "step": step,
        "slot": step_slot(step),
        "sign": step_sign(step),
        "crossing_pair": [step_slot(step) + 1, step_slot(step) + 2],
    }


def normalise_steps(steps):
    if not isinstance(steps, (list, tuple)) or not steps:
        raise InputError("The saved braid order contains no braid steps.")
    word = []
    for item in steps:
        if not isinstance(item, str) or item not in GENERATORS:
            raise InputError("Each braid step must be s1, s1-, s2 or s2-.")
        word.append(item)
    return word


def completions(rows):
    """Enumerate every concrete word consistent with partially hidden rows."""
    unknown = [index for index, row in enumerate(rows) if row == "unknown"]
    if len(unknown) > MAX_UNKNOWN_ROWS:
        raise InputError(
            f"More than {MAX_UNKNOWN_ROWS} braid rows are hidden; supply another view before a decision."
        )

    def build(prefix, remaining):
        if not remaining:
            yield tuple(step for step in prefix if step != "none")
            return
        position = remaining[0]
        for option in ROW_OPTIONS:
            prefix[position] = option
            yield from build(prefix, remaining[1:])

    work = list(rows)
    yield from build(work, unknown)


def plan_braid(target_matrix, pin_count, eyes):
    """Find a braid with one adjacent crossing per pin and the same B3 element.

    Eyes map a pin index to (slot, wanted colour).  Dynamic programming keeps
    the best eye score for every reachable SL(2,Z) matrix and returns the
    shortest lexicographically smallest word on a score tie.
    """
    if pin_count < 1:
        raise InputError("The buckle board marks at least one pin row to weave.")
    if pin_count > 16:
        raise InputError("A single sample order supports at most 16 pinned rows.")
    wanted = {}
    for pin, eye in (eyes or {}).items():
        index = int(pin)
        if not 0 <= index < pin_count:
            raise InputError("A flower eye references a pin row outside the board.")
        slot, colour = int(eye[0]), int(eye[1])
        if slot not in (0, 1) or colour not in (0, 1, 2):
            raise InputError("A flower eye must name an adjacent pair and a rope colour.")
        wanted[index] = (slot, colour)

    # matrix key -> (score, word tuple, current arrangement tuple)
    states = {matrix_key(IDENTITY): (0, (), (0, 1, 2))}
    for pin in range(pin_count):
        following = {}
        for key, (score, word, arrangement) in states.items():
            matrix = ((key[0], key[1]), (key[2], key[3]))
            for step, generator in GENERATORS.items():
                next_arrangement, over = apply_step(arrangement, step)
                gain = 0
                if pin in wanted:
                    slot, colour = wanted[pin]
                    gain = int(step_slot(step) == slot and over == colour)
                candidate = (
                    score + gain,
                    word + (step,),
                    next_arrangement,
                )
                next_key = matrix_key(mat_mul(matrix, generator))
                incumbent = following.get(next_key)
                # All words at this pin have equal length, so the higher eye
                # score wins; lexicographic order only settles exact ties.
                if incumbent is None or candidate[:2] > incumbent[:2]:
                    following[next_key] = candidate
        states = following
        if len(states) > MAX_PLAN_STATES:
            raise InputError("Too many braid arrangements; reduce the number of pinned rows.")
    target = matrix_key(target_matrix)
    if target not in states:
        return None
    score, word, arrangement = states[target]
    return {"score": score, "word": list(word), "bottom_arrangement": arrangement}


def evaluate_receipt(observed_rows, pinned, eye_requirements):
    """Score a returned braid against every completion of the hidden original.

    Each completion is one concrete braid still compatible with the original
    photograph.  A completion is "confirmed" when the return keeps its eyes,
    "rejected" when a visible crossing or eye breaks the order, and "uncertain"
    when hidden evidence prevents the flower check.
    """
    observed = [row if row in ROW_OPTIONS else "unknown" for row in observed_rows]
    visible_steps = [row for row in observed if row in GENERATORS]
    observed_matrix = word_matrix(visible_steps)
    pin_violations = []
    for index, is_pinned in enumerate(pinned):
        if not is_pinned:
            continue
        row = observed[index] if index < len(observed) else "unknown"
        if row == "none":
            pin_violations.append(index)
    arrangement, over_colours = trace_word(visible_steps)
    # Map each observed crossing back to its board row for eye comparisons.
    crossing_row = {}
    cursor = 0
    for index, row in enumerate(observed):
        if row in GENERATORS:
            crossing_row[cursor] = index
            cursor += 1
    eye_checks = []
    for eye in eye_requirements:
        pin, slot, colour = int(eye["pin"]), int(eye["slot"]), int(eye["colour"])
        row_step = observed[pin] if pin < len(observed) else "unknown"
        if row_step == "unknown":
            eye_checks.append({"pin": pin, "slot": slot, "wanted": colour, "status": "unknown"})
        elif row_step == "none" or step_slot(row_step) != slot:
            eye_checks.append({"pin": pin, "slot": slot, "wanted": colour, "status": "rejected"})
        else:
            crossing_index = next(
                order for order, board_row in crossing_row.items() if board_row == pin
            )
            status = "confirmed" if over_colours[crossing_index] == colour else "rejected"
            eye_checks.append({"pin": pin, "slot": slot, "wanted": colour, "status": status})

    verdicts = []
    for index, word in enumerate(completions(observed)):
        matrix = word_matrix(word)
        if matrix != observed_matrix:
            verdicts.append({"completion": index, "status": "rejected", "reason": "different braid element"})
            continue
        if pin_violations:
            verdicts.append({
                "completion": index, "status": "rejected",
                "reason": "pinned row without an adjacent crossing", "rows": pin_violations,
            })
            continue
        if any(check["status"] == "rejected" for check in eye_checks):
            verdicts.append({"completion": index, "status": "rejected", "reason": "flower eye mismatch"})
        elif any(check["status"] == "unknown" for check in eye_checks):
            verdicts.append({"completion": index, "status": "uncertain", "reason": "eye hidden by clamp"})
        else:
            verdicts.append({"completion": index, "status": "confirmed", "reason": "same braid, flowers retained"})
    statuses = {item["status"] for item in verdicts}
    if statuses == {"confirmed"}:
        decision = "accept"
    elif "confirmed" not in statuses and "uncertain" not in statuses:
        decision = "reject"
    else:
        decision = "need_more_evidence"
    return {
        "decision": decision,
        "observed_matrix": matrix_key(observed_matrix),
        "bottom_arrangement": arrangement,
        "eye_checks": eye_checks,
        "pin_violations": pin_violations,
        "completion_verdicts": verdicts,
    }

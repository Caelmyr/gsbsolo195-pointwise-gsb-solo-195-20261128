"""Three-strand braid sample-copy order and receipt workbench operations.

The order operation reads the original photograph, records the old braid word
and the pinned eye board, then chooses an equivalent fixed-end braid that keeps
as many red/blue flowers as possible.  The receipt operation reads a separately
photographed returned braid against the same pins and eyes and decides accept,
reject or need-more-evidence without demanding identical braid steps.
"""

from .braid import (
    COLOUR_NAMES,
    completions,
    evaluate_receipt,
    matrix_key,
    normalise_steps,
    plan_braid,
    step_payload,
    trace_word,
    word_matrix,
)
from .braid_card import (
    annotation_mask,
    geometry,
    measurement_plane,
    read_left_panel,
    read_right_board,
    unknown_mask,
)
from .values import InputError, integer


def _row_report(rows, detail):
    output = []
    for row, item in zip(rows, detail):
        output.append({
            "row": item["row"], "y": item["y"], "step": row,
            "samples": item["samples"],
            "kind": "crossing" if row.startswith("s") else row,
        })
    return output


def braid_order(frame, options):
    geo = geometry(options)
    rows, detail = read_left_panel(frame, geo)
    pins, eyes = read_right_board(frame, geo)
    pinned = [index in pins for index in range(geo.rows)]
    if not pins:
        raise InputError("The buckle board has no green pin rows to weave.")
    hidden = [index for index, row in enumerate(rows) if row == "unknown"]
    target_words = list(completions(rows))
    target_matrices = {matrix_key(word_matrix(word)) for word in target_words}
    if len(target_matrices) > 1:
        raise InputError(
            "Hidden left-panel rows leave the old braid ambiguous; supply another view before issuing the order."
        )
    target_matrix = word_matrix(next(iter(target_words)))
    pin_count = len(pins)
    eye_index = {eye["pin"]: (eye["slot"], eye["colour"]) for eye in eyes}
    planned = plan_braid(target_matrix, pin_count, eye_index)
    if planned is None:
        raise InputError(
            "No braid with one adjacent crossing on every pin row reproduces the old fixed-end braid."
        )
    planned_word = planned["word"]
    bottom, over_colours = trace_word(planned_word)
    original_word = next(iter(target_words))
    original_bottom, _ = trace_word(original_word)

    retained, missed = [], []
    for eye in eyes:
        pin = eye["pin"]
        slot, colour = eye["slot"], eye["colour"]
        step = planned_word[pin]
        kept = step is not None and step in ("s1", "s1-", "s2", "s2-") and step_payload(step)["slot"] == slot and over_colours[pin] == colour
        record = {
            "pin": pin, "slot": slot, "wanted": colour,
            "wanted_colour": COLOUR_NAMES[colour], "retained": bool(kept),
            "planned_step": step, "planned_over": COLOUR_NAMES[over_colours[pin]],
        }
        (retained if kept else missed).append(record)

    steps = [
        dict(step_payload(step), pin=pins[index], over_colour=COLOUR_NAMES[over_colours[index]])
        for index, step in enumerate(planned_word)
    ]
    report = {
        "title": "Three-strand braid copy order",
        "legend": "Equivalent fixed-end braid chosen in B3 from the original photo; clamp-hidden rows stay unknown.",
        "statistics": {
            "old_braid_rows": geo.rows, "crossing_rows": len(original_word),
            "pinned_rows": pin_count, "hidden_rows": len(hidden),
            "flower_eyes": len(eyes), "flowers_retained": len(retained),
            "flowers_missed": len(missed), "same_braid_element": True,
        },
        "card_geometry": geo.payload(),
        "old_rows": _row_report(rows, detail),
        "old_braid_word": list(original_word),
        "old_bottom_colours": [COLOUR_NAMES[item] for item in original_bottom],
        "pins": pins,
        "eyes": [dict(eye, wanted_colour=COLOUR_NAMES[eye["colour"]]) for eye in eyes],
        "planned_steps": steps,
        "planned_word": planned_word,
        "planned_bottom_colours": [COLOUR_NAMES[item] for item in bottom],
        "retained_flowers": retained,
        "missed_flowers": missed,
        "target_matrix": list(matrix_key(target_matrix)),
    }
    arrays = {
        "main": measurement_plane(frame, geo, rows, pins),
        "support": frame.valid,
        "selection": annotation_mask(frame, geo, rows, pins),
        "uncertain": unknown_mask(frame, geo, rows),
    }
    return report, arrays


def _order_guide(options):
    guide = options.get("braid_order")
    if not isinstance(guide, dict):
        raise InputError("Attach the saved braid order to check against.")
    geometry_guide = guide.get("card_geometry")
    if not isinstance(geometry_guide, dict):
        raise InputError("The saved braid order is missing its card geometry.")
    word = normalise_steps(guide.get("planned_word"))
    pins = guide.get("pins")
    eyes = guide.get("eyes")
    if not isinstance(pins, list) or not pins:
        raise InputError("The saved braid order records no pin rows.")
    if not isinstance(eyes, list):
        raise InputError("The saved braid order records no flower eyes.")
    clean_pins = [integer(pin, "Pinned row", 0, 40) for pin in pins]
    clean_eyes = []
    for eye in eyes:
        if not isinstance(eye, dict):
            raise InputError("Each flower eye must be an object.")
        clean_eyes.append({
            "pin": integer(eye.get("pin"), "Eye pin row", 0, 40),
            "slot": integer(eye.get("slot"), "Eye adjacent pair", 0, 1),
            "colour": integer(eye.get("colour"), "Eye wanted colour", 0, 2),
        })
    return geometry_guide, clean_pins, clean_eyes


def braid_receipt(frame, options):
    geometry_guide, pins, eyes = _order_guide(options)
    geo = geometry({**geometry_guide, "braid_rows": geometry_guide["row_count"]})
    # The returned braid lies on the right board, so read and annotate its
    # three rope lines rather than the old braid's left columns.
    rows, detail = read_left_panel(frame, geo, lines=geo.right_lines)
    pinned = [index in pins for index in range(geo.rows)]
    evaluation = evaluate_receipt(rows, pinned, eyes)
    detected_pins, detected_eyes = read_right_board(frame, geo)
    # Pins and eyes are taken from the saved order ("按原钉和原眼").  The receipt
    # photo only corroborates them when they remain visible beside the ropes.
    pin_agreement = sorted(detected_pins) == sorted(pins) if detected_pins else None
    detected_eye_set = {(item["pin"], item["slot"], item["colour"]) for item in detected_eyes}
    expected_eye_set = {(item["pin"], item["slot"], item["colour"]) for item in eyes}
    eye_agreement = detected_eye_set == expected_eye_set if detected_eyes else None
    decision_text = {
        "accept": "Accept: every braid consistent with the evidence keeps the ordered flowers and braid element.",
        "reject": "Reject: no completion of the returned braid matches the original order.",
        "need_more_evidence": "Hold: the visible braid may match, but clamp-hidden rows need another view.",
    }[evaluation["decision"]]
    report = {
        "title": "Three-strand braid copy receipt",
        "legend": "Checks the same fixed-end braid element and ordered flowers; different braid steps are allowed.",
        "decision": {
            "status": evaluation["decision"],
            "reason": decision_text,
        },
        "statistics": {
            "returned_rows": geo.rows,
            "visible_crossings": sum(1 for row in rows if row.startswith("s")),
            "hidden_rows": sum(1 for row in rows if row == "unknown"),
            "pinned_rows": len(pins),
            "pin_violations": len(evaluation["pin_violations"]),
            "confirmed_eyes": sum(1 for item in evaluation["eye_checks"] if item["status"] == "confirmed"),
            "rejected_eyes": sum(1 for item in evaluation["eye_checks"] if item["status"] == "rejected"),
            "unknown_eyes": sum(1 for item in evaluation["eye_checks"] if item["status"] == "unknown"),
            "completions_checked": len(evaluation["completion_verdicts"]),
        },
        "card_geometry": geo.payload(),
        "returned_rows": _row_report(rows, detail),
        "pins": pins,
        "eyes": [dict(eye, wanted_colour=COLOUR_NAMES[eye["colour"]]) for eye in eyes],
        "eye_checks": [
            dict(item, wanted_colour=COLOUR_NAMES[item["wanted"]]) for item in evaluation["eye_checks"]
        ],
        "pin_violations": evaluation["pin_violations"],
        "board_corroboration": {"pins": pin_agreement, "eyes": eye_agreement},
        "bottom_colours": [COLOUR_NAMES[item] for item in evaluation["bottom_arrangement"]],
        "completion_verdicts": evaluation["completion_verdicts"],
        "observed_matrix": list(evaluation["observed_matrix"]),
    }
    arrays = {
        "main": measurement_plane(frame, geo, rows, pins, geo.right_lines),
        "support": frame.valid,
        "selection": annotation_mask(frame, geo, rows, pins, geo.right_lines),
        "uncertain": unknown_mask(frame, geo, rows, geo.right_lines),
    }
    return report, arrays

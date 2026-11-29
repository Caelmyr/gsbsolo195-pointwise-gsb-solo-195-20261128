"""Tests for the B3 three-strand braid workbench."""

import unittest
from datetime import datetime, timezone

import numpy as np

from weavefolio.braid import (
    GENERATORS,
    IDENTITY,
    completions,
    evaluate_receipt,
    mat_mul,
    plan_braid,
    trace_word,
    word_matrix,
)
from weavefolio.braid_card import (
    ROW_COUNT,
    braid_demo_frame,
    geometry,
    read_left_panel,
    read_right_board,
    receipt_frame,
)
from weavefolio.braid_order import braid_order, braid_receipt
from weavefolio.frame import Frame
from weavefolio.values import InputError


WHEN = datetime(2026, 11, 29, 12, 0, tzinfo=timezone.utc)


class BraidMathTests(unittest.TestCase):
    def test_braid_relation_and_inverses(self):
        self.assertEqual(word_matrix(["s1", "s2", "s1"]), word_matrix(["s2", "s1", "s2"]))
        self.assertEqual(word_matrix(["s1", "s1-"]), IDENTITY)
        self.assertEqual(word_matrix(["s2-", "s2"]), IDENTITY)
        self.assertEqual(mat_mul(GENERATORS["s1"], GENERATORS["s1-"]), IDENTITY)

    def test_trace_colours_and_permutation(self):
        bottom, over = trace_word(["s1", "s2", "s1-"])
        # s1: red over; s2: red (now in position 2) over; s1-: beige over.
        self.assertEqual(over, [0, 0, 2])
        self.assertEqual(bottom, (2, 1, 0))

    def test_plan_retains_both_flowers_through_equivalent_word(self):
        word = ["s1", "s2", "s1", "s2-", "s1-", "s2", "s1"]
        target = word_matrix(word)
        eyes = {0: (0, 1), 1: (1, 0)}
        plan = plan_braid(target, len(word), eyes)
        self.assertIsNotNone(plan)
        self.assertEqual(plan["score"], 2)
        self.assertEqual(word_matrix(plan["word"]), target)
        self.assertNotEqual(plan["word"], word)
        bottom, _ = trace_word(plan["word"])
        self.assertEqual(bottom, trace_word(word)[0])

    def test_plan_returns_none_when_pins_cannot_reproduce_element(self):
        # The identity braid cannot be built from a single non-trivial crossing.
        self.assertIsNone(plan_braid(IDENTITY, 1, {}))

    def test_planned_braid_keeps_clamped_end_permutation(self):
        # Ends stay clamped: every equivalent plan must end with the same colours.
        word = ["s2", "s1-", "s2", "s1"]
        target = word_matrix(word)
        expected_bottom = trace_word(word)[0]
        plan = plan_braid(target, len(word), {})
        self.assertIsNotNone(plan)
        self.assertEqual(trace_word(plan["word"])[0], expected_bottom)
        # A different pin count simply has no fixed-end solution rather than a
        # braid that swaps the clamped ends.
        impossible = plan_braid(IDENTITY, 1, {})
        self.assertIsNone(impossible)

    def test_completions_enumerate_hidden_rows(self):
        words = list(completions(["s1", "unknown", "none"]))
        self.assertEqual(len(words), 5)
        self.assertIn(("s1",), words)
        self.assertIn(("s1", "s2"), words)

    def test_too_many_hidden_rows_is_rejected(self):
        with self.assertRaises(InputError):
            list(completions(["unknown"] * 6))


class CardRoundTripTests(unittest.TestCase):
    def setUp(self):
        self.frame, self.word, self.eyes, self.pins = braid_demo_frame(WHEN)
        self.geo = geometry({})

    def test_left_panel_word_round_trip(self):
        rows, _ = read_left_panel(self.frame, self.geo)
        self.assertEqual(rows, self.word + ["none"])

    def test_right_board_pins_and_eyes(self):
        pins, eyes = read_right_board(self.frame, self.geo)
        self.assertEqual(pins, list(self.pins))
        self.assertEqual(
            {(item["pin"], item["slot"], item["colour"]) for item in eyes},
            set(self.eyes),
        )

    def test_support_mask_turns_clamped_rows_unknown(self):
        y = self.geo.row_y(3)
        valid = self.frame.valid.copy()
        valid[y - 7:y + 8, :] = False
        occluded = Frame(self.frame.rgb, valid, self.frame.metadata)
        rows, _ = read_left_panel(occluded, self.geo)
        self.assertEqual(rows[3], "unknown")
        # A hidden crossing hides its row; later crossing rows may also become
        # unresolvable until a row again shows all three rope identities.
        self.assertIn("unknown", rows)
        self.assertEqual(rows[:3], self.word[:3])


class OrderAndReceiptTests(unittest.TestCase):
    def setUp(self):
        self.frame, self.word, self.eyes, self.pins = braid_demo_frame(WHEN)
        self.report, self.arrays = braid_order(self.frame, {})

    def test_order_keeps_flowers_with_equivalent_braid(self):
        self.assertEqual(self.report["statistics"]["flowers_retained"], 2)
        self.assertEqual(self.report["statistics"]["flowers_missed"], 0)
        self.assertEqual(word_matrix(self.report["planned_word"]),
                         word_matrix(self.report["old_braid_word"]))
        self.assertEqual(self.arrays["main"].shape, self.frame.shape)

    def test_receipt_accepts_equivalent_different_steps(self):
        returned = receipt_frame(WHEN, self.report["planned_word"] + ["none"], self.eyes, self.pins)
        receipt, _ = braid_receipt(returned, {"braid_order": self.report})
        self.assertEqual(receipt["decision"]["status"], "accept")

    def test_receipt_rejects_wrong_element(self):
        returned = receipt_frame(WHEN, ["s1"] * (ROW_COUNT - 1) + ["none"], self.eyes, self.pins)
        receipt, _ = braid_receipt(returned, {"braid_order": self.report})
        self.assertEqual(receipt["decision"]["status"], "reject")

    def test_receipt_rejects_original_steps_that_lose_flower(self):
        returned = receipt_frame(WHEN, self.word + ["none"], self.eyes, self.pins)
        receipt, _ = braid_receipt(returned, {"braid_order": self.report})
        self.assertEqual(receipt["decision"]["status"], "reject")
        self.assertGreaterEqual(receipt["statistics"]["rejected_eyes"], 1)

    def test_receipt_rejects_missing_crossing_on_pin_row(self):
        # Drop one crossing; the pinned row becomes a straight gap.
        broken = self.report["planned_word"].copy()
        broken[2] = "none"
        returned = receipt_frame(WHEN, broken + ["none"], self.eyes, self.pins)
        receipt, _ = braid_receipt(returned, {"braid_order": self.report})
        self.assertEqual(receipt["decision"]["status"], "reject")
        self.assertIn(2, receipt["pin_violations"])

    def test_receipt_hold_when_clamp_hides_evidence(self):
        returned = receipt_frame(WHEN, self.report["planned_word"] + ["none"], self.eyes, self.pins)
        y = geometry({}).row_y(3)
        valid = returned.valid.copy()
        valid[y - 7:y + 8, :] = False
        occluded = Frame(returned.rgb, valid, returned.metadata)
        receipt, _ = braid_receipt(occluded, {"braid_order": self.report})
        self.assertEqual(receipt["decision"]["status"], "need_more_evidence")
        self.assertGreaterEqual(receipt["statistics"]["hidden_rows"], 1)

    def test_receipt_hold_means_some_completion_still_possible(self):
        rows = ["s1", "unknown", "s2", "none"]
        pinned = [True, True, True, False]
        # The eye sits on the clamp-hidden row, so no completion can confirm it
        # but visible rows still leave at least one matching completion.
        eyes = [{"pin": 1, "slot": 0, "colour": 0}]
        result = evaluate_receipt(rows, pinned, eyes)
        statuses = {item["status"] for item in result["completion_verdicts"]}
        self.assertIn("uncertain", statuses)
        self.assertEqual(result["decision"], "need_more_evidence")

    def test_receipt_mixed_completions_request_more_evidence(self):
        # A hidden row splits completions into one matching and several not.
        result = evaluate_receipt(
            ["s1", "unknown", "none"], [True, True, False],
            [{"pin": 0, "slot": 0, "colour": 0}],
        )
        statuses = {item["status"] for item in result["completion_verdicts"]}
        self.assertIn("confirmed", statuses)
        self.assertIn("rejected", statuses)
        self.assertEqual(result["decision"], "need_more_evidence")

    def test_receipt_all_completions_wrong_is_rejected(self):
        result = evaluate_receipt(
            ["s1", "unknown", "none"], [True, True, False],
            [{"pin": 0, "slot": 0, "colour": 1}],
        )
        self.assertTrue(all(v["status"] == "rejected" for v in result["completion_verdicts"]))
        self.assertEqual(result["decision"], "reject")

    def test_order_requires_pins(self):
        frame, _, _, _ = braid_demo_frame(WHEN)
        # Remove every green pin by recolouring that column with paper colour.
        rgb = frame.rgb.copy()
        geo = geometry({})
        for pin in self.pins:
            y = geo.row_y(pin)
            rgb[y - 4:y + 5, geo.pin_x - 4:geo.pin_x + 5] = (236, 232, 218)
        blank = Frame(rgb, frame.valid, frame.metadata)
        with self.assertRaises(InputError):
            braid_order(blank, {})


if __name__ == "__main__":
    unittest.main()

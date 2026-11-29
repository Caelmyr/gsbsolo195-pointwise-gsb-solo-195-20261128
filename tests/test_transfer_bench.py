"""Tests for the flat-bed transfer proofing bench."""
import io
import unittest

import numpy as np
from PIL import Image

from weavefolio.transfer_bench import (
    KNITOUT_HEADER, RACK_STOPS, knitout_for_plan, plan_transfers,
    read_proofing_card, sample_card_image, verify_knitout,
)

PALETTE = [
    (204, 63, 63), (224, 148, 48), (228, 205, 67), (86, 168, 87),
    (74, 132, 204), (96, 84, 176), (176, 92, 168),
]


def make_card(capacities, chip_loops):
    """capacities: six grid-step counts; chip_loops: per-needle pair of loop ids."""
    rgb = np.full((52, 90, 3), [238, 235, 226], dtype=np.uint8)
    for i, colour in enumerate(PALETTE):
        x = 10 + i * 10
        rgb[8:13, x - 2:x + 3] = colour
        if i < 6:
            origin = 10 + i * 10
            for dot in range(capacities[i] + 1):
                xx = origin + dot * 3
                if xx < 90:
                    rgb[25, xx] = (15, 15, 15)
    for needle, pair in enumerate(chip_loops):
        x = 10 + needle * 10
        rgb[37:40, x - 1:x + 2] = PALETTE[pair[0]]
        rgb[37:40, x + 2:x + 5] = PALETTE[pair[1]]
    return np.array(rgb, dtype=np.uint8)


def png_bytes(rgb):
    out = io.BytesIO()
    Image.fromarray(rgb).save(out, format="PNG")
    return out.getvalue()


class CardReadingTests(unittest.TestCase):
    def test_sample_card_round_trip(self):
        card = read_proofing_card(sample_card_image())
        self.assertEqual(card["capacities"], [3, 3, 3, 3, 3, 3])
        self.assertEqual(len(card["loop_colours"]), 7)
        # both chips at needles 2 and 4 ask for loop 6 in the sample
        self.assertIn(6, card["chips"][2]["wanted_loops"])
        self.assertIn(6, card["chips"][4]["wanted_loops"])

    def test_capacities_follow_dot_counts(self):
        card = read_proofing_card(png_bytes(make_card([1, 2, 3, 0, 2, 1],
                                                       [(i, i) for i in range(7)])))
        self.assertEqual(card["capacities"], [1, 2, 3, 0, 2, 1])

    def test_unknown_chip_colour_is_flagged_not_fatal(self):
        rgb = make_card([3] * 6, [(i, i) for i in range(7)])
        rgb[37:40, 9:12] = (5, 5, 5)                    # neither loop colour
        card = read_proofing_card(png_bytes(rgb))
        self.assertEqual(card["chips"][0]["wanted_loops"], [0])
        self.assertTrue(card["unmatched_colours"])


class PlanningTests(unittest.TestCase):
    def test_identity_needs_no_transfers(self):
        plan = plan_transfers([1] * 6, [[i] for i in range(7)])
        self.assertEqual(plan["transfer_count"], 0)
        self.assertEqual(plan["final_order"], list(range(7)))
        self.assertEqual(plan["honoured_count"], 7)

    def test_conflicting_chips_keep_at_most_one(self):
        plan = plan_transfers([3] * 6, [[], [], [6], [], [6], [], []])
        self.assertEqual(plan["honoured_count"], 1)
        self.assertEqual(plan["honoured_needles"], [4])

    def test_tight_yarn_blocks_every_permutation(self):
        self.assertIsNone(plan_transfers([0] * 6, [[3], [], [], [], [], [], []]))

    def test_generated_knitout_always_verifies(self):
        import random
        random.seed(31)
        for _ in range(120):
            caps = [random.randrange(5) for _ in range(6)]
            chips = [[random.randrange(7)] for _ in range(7)]
            plan = plan_transfers(caps, chips)
            if plan is None:
                continue
            result = verify_knitout(knitout_for_plan(plan), caps, chips)
            self.assertTrue(result["safe"], result)
            self.assertEqual(result["final_order"], plan["final_order"])

    def test_plan_returns_to_front_needles_one_loop_each(self):
        plan = plan_transfers([4] * 6, [[6 - i] for i in range(7)])
        self.assertEqual(sorted(plan["final_order"]), list(range(7)))
        for traj in plan["trajectories"]:
            self.assertEqual(traj[-1][0], "f")
            self.assertIn(traj[-1][1], range(7))


class VerificationTests(unittest.TestCase):
    def setUp(self):
        self.caps = [2] * 6
        self.chips = [[], [], [6], [], [6], [], []]
        plan = plan_transfers(self.caps, self.chips)
        self.good = knitout_for_plan(plan)

    def test_good_file_passes(self):
        result = verify_knitout(self.good, self.caps, self.chips)
        self.assertTrue(result["safe"])
        self.assertEqual(result["honoured_count"], 1)

    def test_missing_header_rejected(self):
        result = verify_knitout(self.good.replace(KNITOUT_HEADER + "\n", ""),
                                self.caps, self.chips)
        self.assertFalse(result["safe"])
        self.assertEqual(result["step"], 0)

    def test_wrong_rack_schedule_rejected(self):
        result = verify_knitout(self.good.replace("rack -1", "rack +1", 1),
                                self.caps, self.chips)
        self.assertFalse(result["safe"])
        self.assertIn("schedule", result["error"])

    def test_non_facing_xfer_rejected(self):
        result = verify_knitout(self.good.replace("xfer f6 b4", "xfer f6 b3", 1),
                                self.caps, self.chips)
        self.assertFalse(result["safe"])
        self.assertIn("facing", result["error"])

    def test_stacking_rejected(self):
        text = ";!knitout-2\nrack 0\nxfer f0 b0\nxfer f1 b0\nrack +2\nrack -1\nrack 0\n"
        result = verify_knitout(text, self.caps, self.chips)
        self.assertFalse(result["safe"])

    def test_empty_source_rejected(self):
        text = ";!knitout-2\nrack 0\nxfer b3 f3\nrack +2\nrack -1\nrack 0\n"
        result = verify_knitout(text, self.caps, self.chips)
        self.assertFalse(result["safe"])
        self.assertIn("no live loop", result["error"])

    def test_foreign_opcode_rejected(self):
        result = verify_knitout(self.good.replace("rack +2", "knit f0 +", 1),
                                self.caps, self.chips)
        self.assertFalse(result["safe"])

    def test_mid_run_snap_reported_with_segment(self):
        text = ";!knitout-2\nrack 0\nxfer f6 b6\nrack +2\nrack -1\nrack 0\n"
        result = verify_knitout(text, [1] * 6, [])
        self.assertFalse(result["safe"])
        self.assertEqual(result["segment"], 5)
        self.assertIn("segment 5", result["error"])

    def test_truncated_schedule_rejected(self):
        text = "\n".join(self.good.splitlines()[:-1]) + "\n"
        result = verify_knitout(text, self.caps, self.chips)
        self.assertFalse(result["safe"])

    def test_bad_needle_name_rejected(self):
        result = verify_knitout(self.good.replace("xfer f6 b4", "xfer f6 x4", 1),
                                self.caps, self.chips)
        self.assertFalse(result["safe"])

    def test_needle_outside_range_rejected(self):
        text = self.good.replace("xfer f6 b4", "xfer f6 b9", 1)
        result = verify_knitout(text, self.caps, self.chips)
        self.assertFalse(result["safe"])

    def test_same_bed_transfer_rejected(self):
        text = self.good.replace("xfer f6 b4", "xfer f6 f4", 1)
        result = verify_knitout(text, self.caps, self.chips)
        self.assertFalse(result["safe"])

    def test_redundant_rack_zero_accepted(self):
        result = verify_knitout(KNITOUT_HEADER + "\nrack 0\nrack +2\nrack -1\nrack 0\n",
                                [1] * 6, [])
        self.assertTrue(result["safe"], result)

    def test_comments_and_blank_lines_ignored(self):
        text = KNITOUT_HEADER + "\n; machine note\n\nrack 0 ; start\nrack +2\nrack -1\nrack 0\n"
        result = verify_knitout(text, [1] * 6, [])
        self.assertTrue(result["safe"])


if __name__ == "__main__":
    unittest.main()

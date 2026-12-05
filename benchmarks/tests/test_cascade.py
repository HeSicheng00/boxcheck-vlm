import unittest

from benchmarks.cascade import final_verdict, metrics
from benchmarks.terra import list_price, parse_response, payload


class CascadeTests(unittest.TestCase):
    def setUp(self):
        self.sample = {"id": "sample", "expected_defect": True, "family": "geometry", "error_type": "box_off"}

    def test_only_review_uses_the_terra_verdict(self):
        def first_stage(probability):
            return {"scores": {"criteria": {"p_defect": probability}}}

        accepted = final_verdict(self.sample, {"defect": True}, first_stage(.10), .10)
        flagged = final_verdict(self.sample, {"defect": False}, first_stage(.80), .10)
        reviewed = final_verdict(self.sample, {"defect": True}, first_stage(.60), .10)
        self.assertEqual((accepted["verdict"], accepted["terra_called"]), ("pass", False))
        self.assertEqual((flagged["verdict"], flagged["terra_called"]), ("defect", False))
        self.assertEqual((reviewed["verdict"], reviewed["terra_called"]), ("defect", True))
        self.assertEqual(metrics([accepted, flagged, reviewed])["defects_passed"], 1)

    def test_failed_verdict_remains_unresolved(self):
        first_failure = final_verdict(self.sample, {"defect": False}, {}, .1)
        terra_failure = final_verdict(self.sample, {})
        self.assertEqual((first_failure["verdict"], first_failure["terra_called"]), ("unresolved", False))
        self.assertEqual((terra_failure["verdict"], terra_failure["terra_called"]), ("unresolved", True))
        self.assertEqual(metrics([first_failure, terra_failure])["unresolved"], 2)

    def test_terra_uses_a_boolean_verdict_and_does_not_send_the_label(self):
        request = payload({**self.sample, "proposed_class": "car", "class_description": "", "image_mime": "image/jpeg"}, b"jpg")
        self.assertNotIn("expected_defect", str(request))
        self.assertNotIn("box_off", str(request))
        self.assertIn("Yes:", str(request))
        parts = [{"type": "output_text", "text": '{"defect":false}'}]
        body = {"status": "completed", "output": [{"type": "message", "content": parts}]}
        self.assertIs(parse_response(body)["defect"], False)
        parts[0] = {"type": "refusal"}
        self.assertEqual(parse_response(body)["error"], "refusal")
        self.assertEqual(parse_response({"status": "incomplete"})["error"], "incomplete_response")

    def test_terra_cost_includes_all_billed_output_tokens(self):
        self.assertAlmostEqual(list_price({"input_tokens": 1000, "output_tokens": 100}), .0015)
        self.assertIsNone(list_price({"input_tokens": 1000}))

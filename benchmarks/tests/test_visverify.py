import base64
import unittest

from benchmarks.summarize import binary_metrics, disposition, summarize_split
from benchmarks.compare import matched_rows
from benchmarks.visverify import openai_input_cost, parse_response, request_payload


class VisVerifyTests(unittest.TestCase):
    def test_openai_reuses_the_same_evidence_and_prompt_wording(self):
        sample = {
            "image_mime": "image/jpeg", "proposed_class": "bus", "class_description": "Public transit vehicle.",
            "expected_defect": True, "error_type": "box_background",
        }
        payload = request_payload(sample, b"crop", "openai")
        gemini_payload = request_payload(sample, b"crop")
        image, text = payload["input"][0]["content"]
        self.assertEqual(base64.b64decode(image["image_url"].split(",")[1]), b"crop")
        self.assertEqual(text["text"], gemini_payload["input"][1]["text"])
        baseline, criteria = payload["questions"]
        self.assertEqual(baseline["instructions"], gemini_payload["questions"]["baseline"]["instructions"])
        for description in gemini_payload["questions"]["criteria"]["criteria"].values():
            self.assertIn(description, criteria["instructions"])
        self.assertEqual(payload["prompt_cache_options"], {"mode": "explicit"})
        self.assertNotIn("box_background", str(payload))

    def test_openai_refusal_missing_and_valid_probability(self):
        parsed = parse_response({"answers": [
            {"type": "predicate", "name": "criteria", "probability": 0.75},
            {"type": "refusal", "name": "baseline", "refusal": "Unavailable"},
        ], "usage": {"input_tokens": 42}}, "openai")
        self.assertEqual(parsed["scores"]["criteria"]["p_defect"], 0.75)
        self.assertEqual(parsed["errors"], {"baseline": "refusal"})
        self.assertEqual(parsed["usage"], {"input_tokens": 42})
        self.assertEqual(parse_response({"answers": []}, "openai")["errors"]["baseline"], "missing_answer")

    def test_provider_pairs_join_on_id_instead_of_position(self):
        def row(identifier, probability):
            return {"id": identifier, "expected_defect": True, "scores": {"baseline": {"p_defect": probability}}}

        pairs = matched_rows([row("a", .1), row("b", .2), row("c", .3)], [row("c", .9), row("a", .6)], "baseline")
        self.assertEqual([item["id"] for item in pairs], ["a", "c"])
        self.assertEqual([item["scores"]["criteria"]["p_defect"] for item in pairs], [.6, .9])

    def test_openai_cost_accounts_for_cached_tokens_once(self):
        self.assertAlmostEqual(openai_input_cost({"input_tokens": 1000}), .0001)
        self.assertAlmostEqual(openai_input_cost({"input_tokens": 1000, "input_tokens_details": {
            "cached_tokens": 100, "cache_write_tokens": 200,
        }}), .000096)
        self.assertAlmostEqual(openai_input_cost({"input_tokens": 300_000}), .06)
        self.assertIsNone(openai_input_cost({}))

    def test_paired_request_shares_image_and_does_not_send_ground_truth(self):
        payload = request_payload({
            "image_mime": "image/png", "proposed_class": "bus", "class_description": "Public transit vehicle.",
            "expected_defect": True, "error_type": "box_background", "gt_class": "secret ground truth",
        }, b"same image")
        self.assertEqual(len(payload["input"]), 2)
        self.assertEqual(base64.b64decode(payload["input"][0]["data"]), b"same image")
        self.assertEqual(payload["questions"]["baseline"]["instructions"], payload["questions"]["criteria"]["instructions"])
        self.assertIn("criteria", payload["questions"]["criteria"])
        self.assertNotIn("box_background", str(payload))
        self.assertNotIn("secret ground truth", str(payload))

    def test_missing_and_invalid_answers_remain_independent(self):
        parsed = parse_response({"answers": {"baseline": {"type": "noul", "noul": 0.7}}})
        self.assertEqual(parsed["scores"]["baseline"]["p_defect"], 0.7)
        self.assertEqual(parsed["errors"], {"criteria": "missing_answer"})
        for invalid in (True, "0.9", -0.1, 1.1, float("nan")):
            with self.subTest(invalid=invalid):
                parsed = parse_response({"answers": {"criteria": {"type": "noul", "noul": invalid}}})
                self.assertEqual(parsed["errors"]["criteria"], "invalid_probability")

    def test_probability_of_yes_means_defect_including_at_the_boundary(self):
        rows = [
            {"expected_defect": True, "scores": {"baseline": {"p_defect": 0.5}}},
            {"expected_defect": False, "scores": {"baseline": {"p_defect": 0.49}}},
        ]
        self.assertEqual(binary_metrics(rows, "baseline")["correct"], 2)
        self.assertEqual(disposition(0.1, 0.1), "pass")
        self.assertEqual(disposition(0.1001, 0.1), "review")
        self.assertEqual(disposition(0.8, 0.1), "defect")
        self.assertEqual(disposition(0.0, 0.0), "review")
        self.assertEqual(disposition(None, 0.1), "failed")

    def test_failed_pairs_do_not_disappear_from_attempted_or_routing_counts(self):
        rows = [{
            "id": "missing", "elapsed_ms": 8, "family": "wrong_target", "error_type": "box_background",
            "expected_defect": True, "scores": {"baseline": {"p_defect": 0.02}},
        }]
        result = summarize_split(rows, 0.1)
        self.assertEqual(result["paired"], 0)
        self.assertEqual(result["attempted"], 1)
        self.assertEqual(result["variants"]["baseline"]["bad_pass"], 1)
        self.assertEqual(result["variants"]["criteria"]["routing"]["failed"], 1)

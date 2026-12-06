from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from benchmarks.live_cascade import DEFAULT_MANIFEST, Journal, RunStopped, benchmark_samples, read_journal
from benchmarks.live_report import route_rows, summarize
from boxcheck import providers
from boxcheck.coco_audit import STAGE_ESTIMATES


class BenchmarkTests(unittest.TestCase):
    def test_fixed_sample_and_budget(self):
        _, dev, test = benchmark_samples(DEFAULT_MANIFEST)
        self.assertEqual(Counter(row["family"] for row in dev),
                         {"correct": 4, "class_swap": 1, "geometry": 1, "wrong_target": 1, "mixed": 1})
        self.assertEqual(len({row["photo_key"] for row in dev + test}), 328)
        self.assertLess(328 * sum(STAGE_ESTIMATES.values()), 10)

    def test_providers_share_questions_and_keep_truth_local(self):
        sample = {"proposed_class": "car", "class_description": "", "image_mime": "image/jpeg",
                  "expected_defect": True, "error_type": "class_swap_random"}
        for stage in ("luna", "gemini"):
            payload = providers.decision_payload(stage, sample, b"crop")
            questions = payload["questions"]
            actual = (dict((row["name"], row["instructions"]) for row in questions) if stage == "luna"
                      else {name: row["instructions"] for name, row in questions.items()})
            self.assertEqual(actual, providers.BOX_QUESTIONS)
            self.assertNotIn("class_swap_random", str(payload))
            self.assertNotIn("expected_defect", str(payload))

    def test_gemini_noul_and_terra_booleans_have_distinct_contracts(self):
        decision = providers.parse_decision({
            "answers": {"identity": {"type": "noul", "noul": .8, "confidence": .1}, "fit": {"type": "refusal"}},
            "usage": {"total_input_tokens": 600},
        }, "gemini")
        self.assertEqual(providers.defect_flags(decision), ("identity",))
        self.assertEqual(decision["errors"], {"fit": "refusal"})
        self.assertAlmostEqual(providers.gemini_input_cost(decision["usage"]), .00006)
        for text in ('{"identity": false, "fit": true}', '{"identity": false}', '{"identity": true, "fit": 1}'):
            response = providers.parse_response({
                "status": "completed", "output": [{"type": "message", "content": [{"type": "output_text", "text": text}]}],
            })
            if text == '{"identity": false, "fit": true}':
                self.assertEqual(response["checks"], {"identity": False, "fit": True})
            else:
                self.assertEqual(response["error"], "invalid_verdict")

    def test_journal_resumes_and_stops_with_charge_reservation(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "requests.jsonl"
            log = Journal(path)
            sender = Mock(return_value={"usage": {"total_input_tokens": 200}})
            log.call("done", "gemini", sender)
            log.append({"id": "uncertain", "stage": "luna", "event": "started"})
            resumed = Journal(path)
            resumed.call("done", "gemini", sender)
            self.assertEqual(resumed.call("uncertain", "luna", sender)["error"], "interrupted")
            sender.assert_called_once()
            with patch("benchmarks.live_cascade.RUN_CAP", .001), self.assertRaises(RunStopped):
                resumed.call("blocked", "terra", sender)
            self.assertNotIn(("blocked", "terra"), read_journal(path))

    def test_report_replays_with_shared_terra_call(self):
        samples = [{"id": "a", "expected_defect": True, "family": "geometry", "error_type": "box_off"}]
        results = {
            ("a", "luna"): {"scores": {"fit": {"p_defect": .8}}, "usage": {"input_tokens": 100}},
            ("a", "gemini"): {"scores": {}, "usage": {"total_input_tokens": 100}},
            ("a", "terra"): {"checks": {"identity": False, "fit": True},
                            "usage": {"input_tokens": 100, "output_tokens": 20}},
        }
        luna = summarize(route_rows(samples, results, "luna-terra"))
        gemini = summarize(route_rows(samples, results, "gemini-terra"))
        self.assertEqual((luna["terra_calls"], luna["correct"]), (0, 1))
        self.assertEqual((gemini["terra_calls"], gemini["correct"]), (1, 1))
        self.assertAlmostEqual(gemini["cost"]["known_usd"], .00021)

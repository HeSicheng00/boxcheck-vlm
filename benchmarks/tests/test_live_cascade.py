from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from benchmarks.live_cascade import Journal, RunStopped, lock_directory, read_journal, route, stages_for
from benchmarks.live_report import outcome, summarize
from benchmarks.visverify import parse_response, request_payload


class LiveCascadeTests(unittest.TestCase):
    def test_single_question_keeps_criterion_and_accepts_one_answer(self):
        sample = {"proposed_class": "car", "class_description": "", "image_mime": "image/jpeg"}
        payload = request_payload(sample, b"crop", "openai", arms=("criteria",))
        self.assertEqual([item["name"] for item in payload["questions"]], ["criteria"])
        response = {"answers": [{"type": "predicate", "name": "criteria", "probability": .8}]}
        result = parse_response(response, "openai", arms=("criteria",))
        self.assertEqual(result["errors"], {})
        self.assertEqual(route(result), "luna_high_defect")
        result["scores"]["criteria"]["p_defect"] = .79
        self.assertEqual(route(result), "review")
        self.assertEqual(route({"request_error": "timeout"}), "luna_failed")

    def test_pair_alternates_order_and_modes_are_independent(self):
        self.assertEqual(stages_for("paired", "test", 0), ("luna", "fallback", "baseline"))
        self.assertEqual(stages_for("paired", "test", 1), ("baseline", "luna", "fallback"))
        self.assertEqual(stages_for("terra", "test", 1), ("baseline",))
        self.assertEqual(stages_for("luna-terra", "dev", 1), ("luna",))

    def test_journal_resume_skips_completed_and_unconfirmed_requests(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "requests.jsonl"
            journal = Journal(path)
            sender = Mock(return_value={"defect": False, "usage": {"input_tokens": 100, "output_tokens": 10}})
            journal.call("done", "baseline", sender)
            journal.append({"event": "started", "id": "interrupted", "stage": "luna"})
            resumed = Journal(path)
            self.assertIs(resumed.call("done", "baseline", sender)["defect"], False)
            self.assertEqual(resumed.call("interrupted", "luna", sender)["error"], "interrupted")
            sender.assert_called_once()

    def test_fatal_failure_stops_without_resending_and_is_persisted(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "requests.jsonl"
            journal = Journal(path)
            with self.assertRaises(RunStopped):
                journal.call("sample", "luna", lambda: {"request_error": "http_429"})
            sender = Mock()
            with self.assertRaises(RunStopped):
                journal.call("other", "luna", sender)
            sender.assert_not_called()
            self.assertEqual(read_journal(path)["sample", "luna"]["request_error"], "http_429")

    def test_budget_stops_before_writing_or_sending_an_attempt(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "requests.jsonl"
            sender = Mock()
            with patch("benchmarks.live_cascade.RUN_LIMIT_USD", .001), self.assertRaises(RunStopped):
                Journal(path).call("sample", "fallback", sender)
            sender.assert_not_called()
            self.assertFalse(path.exists())

    def test_output_lock_excludes_another_run_and_releases(self):
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            with lock_directory(directory):
                with self.assertRaises(RunStopped), lock_directory(directory):
                    self.fail("Acquired an already held output lock.")
            with lock_directory(directory):
                self.assertTrue((directory / ".running").exists())

    def test_fallback_cost_and_latency_exclude_paired_baseline(self):
        sample = {"id": "a", "expected_defect": True, "family": "geometry", "error_type": "box_off"}
        log = {
            ("a", "luna"): {"elapsed_ms": 100, "usage": {"input_tokens": 100}, "request_error": "timeout"},
            ("a", "fallback"): {"elapsed_ms": 700, "error": "refusal", "usage": {"input_tokens": 100, "output_tokens": 30}},
            ("a", "baseline"): {"elapsed_ms": 900, "defect": True},
        }
        item = outcome(sample, log, "luna-terra")
        self.assertEqual((item["route"], item["verdict"], item["elapsed_ms"]), ("luna_failed", "unresolved", 800))
        result = summarize([item])
        self.assertEqual(result["conservative_missed_defects"], 1)
        self.assertEqual(result["stage_calls"], {"luna": 1, "fallback": 1})
        self.assertAlmostEqual(result["cost"]["known_list_price_usd"], .00026)

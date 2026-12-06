import json
from contextlib import closing
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from boxcheck import demo, providers
from boxcheck.cli import audit, credentials, main
from boxcheck.coco_audit import AuditStopped, Journal, case_result, estimate


class CocoCliTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.annotations, self.images = demo.build(self.root / "data")

    def test_installed_demo_has_browsable_three_outcome_report(self):
        output = self.root / "report"
        self.assertEqual(main(["demo", "--output", str(output)]), 0)
        report = json.loads((output / "report.json").read_text(encoding="utf-8"))
        self.assertEqual(report["summary"]["outcomes"], {"defect": 1, "pass": 1, "unresolved": 1})
        self.assertEqual(report["schema_version"], 2)
        self.assertEqual(report["items"][0]["checks"], {"identity": "pass", "fit": "defect"})
        self.assertTrue((output / "demo-input" / "PHOTO_CREDITS.md").is_file())
        self.assertTrue(all((output / box["crop"]).is_file() and (output / box["frame"]).is_file() for box in report["items"]))
        self.assertIn("Scripted mock verdicts", (output / "index.html").read_text(encoding="utf-8"))

    def test_coco_predictions_use_dataset_index_and_preserve_score(self):
        output = self.root / "predicted"
        predictions = self.root / "results.json"
        predictions.write_text(json.dumps([{"image_id": 22, "category_id": 2, "bbox": [10, 20, 20.5, 30], "score": .71}]))
        self.assertEqual(audit(self.annotations, self.images, "mock", output, predictions=predictions), 0)
        report = json.loads((output / "report.json").read_text(encoding="utf-8"))
        box, = report["items"]
        self.assertEqual((box["image_id"], box["label"], box["bbox_xyxy"], box["score"]),
                         (22, "cardboard box", [10, 20, 30.5, 50], .71))
        self.assertEqual(box["prediction_id"], "prediction-000001")
        self.assertEqual(report["summary"]["images"], 2)

    def test_invalid_input_and_crowd_are_reported_without_escaping_image_root(self):
        raw = json.loads(self.annotations.read_text())
        raw["images"][1]["file_name"] = "../not-an-image.png"
        raw["categories"][0]["name"] = "<script>item</script>"
        raw["annotations"][0]["bbox"] = [-1, 0, 2, 2]
        raw["annotations"][1]["iscrowd"] = 1
        raw["annotations"].extend([
            {"image_id": 21, "category_id": 99, "id": 204, "bbox": [1, 2, 3, 4]},
            {"image_id": 22, "category_id": 1, "id": 205, "bbox": [1, 2, 3, 4]},
        ])
        self.annotations.write_text(json.dumps(raw))
        output = self.root / "invalid"
        audit(self.annotations, self.images, "mock", output)
        report = json.loads((output / "report.json").read_text(encoding="utf-8"))
        self.assertEqual(report["summary"]["outcomes"], {"invalid": 4, "skipped": 1})
        self.assertIn("inside the image directory", report["frames"][1]["error"])
        self.assertNotIn("<script>item</script>", (output / "index.html").read_text(encoding="utf-8"))

    def test_dry_run_does_not_send_or_create_a_report(self):
        output = self.root / "dry"
        with patch("boxcheck.cli.credentials", side_effect=AssertionError("Unexpected live setup")):
            audit(self.annotations, self.images, "luna-terra", output, dry_run=True, max_boxes=1)
        self.assertFalse(output.exists())
        self.assertLessEqual(estimate("terra", 2) + estimate("luna-terra", 2), .046)
        self.assertGreater(estimate("luna-terra", 1000), 10)
        self.assertGreater(estimate("gemini-terra", 1), estimate("terra", 1))

    def test_cascade_high_score_and_failed_fallback(self):
        for mode, stage in (("luna-terra", "luna"), ("gemini-terra", "gemini")):
            sender = Mock(return_value={"scores": {"fit": {"p_defect": .80}}, "errors": {"identity": "refusal"}})
            result = case_result(mode, sender)
            self.assertEqual(result["status"], "defect")
            self.assertEqual(result["checks"], {"identity": "unreviewed", "fit": "defect"})
            sender.assert_called_once_with(stage)
            sender = Mock(side_effect=[{"scores": {"identity": {"p_defect": .79}}}, {"error": "refusal"}])
            result = case_result(mode, sender)
            self.assertEqual((result["status"], result["route"], result["reason"]),
                             ("unresolved", "terra_review", "refusal"))
            self.assertEqual([call.args[0] for call in sender.call_args_list], [stage, "terra"])

    def test_resume_keeps_completed_and_interrupted_stages(self):
        db = self.root / "audit.sqlite3"
        sender = Mock(return_value={"checks": {"identity": True, "fit": False},
                                    "usage": {"input_tokens": 200, "output_tokens": 20}})
        with closing(sqlite3.connect(db)) as connection:
            journal = Journal(connection, "digest")
            journal.call("one", "terra", sender)
            with self.assertRaises(RuntimeError):
                journal.call("two", "luna", Mock(side_effect=RuntimeError("interruption")))
            resumed = Journal(connection, "digest")
            self.assertTrue(resumed.call("one", "terra", sender)["checks"]["identity"])
            self.assertEqual(resumed.call("two", "luna", sender)["error"], "interrupted")
            sender.assert_called_once()
            with self.assertRaises(ValueError):
                Journal(connection, "other")

    def test_provider_failure_and_spend_limit_prevent_new_unbudgeted_attempts(self):
        with closing(sqlite3.connect(":memory:")) as connection:
            journal = Journal(connection, "digest")
            with self.assertRaises(AuditStopped):
                journal.call("one", "luna", Mock(return_value={"error": "http_429"}))
            self.assertEqual(journal.results["one", "luna"]["error"], "http_429")
            with patch("boxcheck.coco_audit.RUN_CAP", .001), self.assertRaises(AuditStopped):
                journal.call("two", "terra", Mock(side_effect=AssertionError("Unexpected request")))

    def test_luna_refusal_is_not_a_high_defect_score(self):
        body = {"answers": [{"name": "identity", "type": "refusal"}]}
        self.assertEqual(providers.parse_decision(body, "luna")["errors"],
                         {"identity": "refusal", "fit": "missing_answer"})

    def test_gemini_mode_uses_both_credentials_and_reports_both_checks(self):
        output = self.root / "live"
        gemini = {"scores": {"fit": {"p_defect": .56}}, "usage": {"total_input_tokens": 100}}
        terra = {"checks": {"identity": False, "fit": True}, "usage": {"input_tokens": 150, "output_tokens": 20}}
        with (patch.dict("os.environ", {"OPENAI_API_KEY": "openai-test", "GEMINI_API_KEY": "gemini-test"}),
              patch("boxcheck.providers.request_stage", side_effect=[gemini, terra]) as sender):
            self.assertEqual(audit(self.annotations, self.images, "gemini-terra", output, max_boxes=1), 0)
            self.assertEqual(audit(self.annotations, self.images, "gemini-terra", output, max_boxes=1), 0)
        self.assertEqual([call.args[1:3] for call in sender.call_args_list],
                         [("gemini-test", "gemini"), ("openai-test", "terra")])
        data = json.loads((output / "report.json").read_text(encoding="utf-8"))
        self.assertEqual(data["summary"]["input_tokens"], 250)
        self.assertEqual(data["items"][0]["checks"], {"identity": "pass", "fit": "defect"})
        self.assertIn("score 0.560", (output / "index.html").read_text(encoding="utf-8"))
        with patch.dict("os.environ", {"OPENAI_API_KEY": "openai-test", "GEMINI_API_KEY": ""}):
            with self.assertRaisesRegex(ValueError, "GEMINI_API_KEY"):
                credentials("gemini-terra")

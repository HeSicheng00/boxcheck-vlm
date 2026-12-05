import json
from contextlib import closing
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from boxcheck import demo, providers
from boxcheck.cli import audit, main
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
        self.assertLessEqual(estimate("terra", 2) + estimate("luna-terra", 2), .043)
        self.assertGreater(estimate("luna-terra", 1000), 10)

    def test_cascade_high_score_and_failed_fallback(self):
        sender = Mock(return_value={"p_defect": .80})
        self.assertEqual(case_result("luna-terra", sender)["status"], "defect")
        sender.assert_called_once_with("luna")
        sender = Mock(side_effect=[{"error": "timeout"}, {"error": "refusal"}])
        result = case_result("luna-terra", sender)
        self.assertEqual((result["status"], result["route"], result["reason"]), ("unresolved", "luna_failed", "refusal"))

    def test_resume_keeps_completed_and_interrupted_stages(self):
        db = self.root / "audit.sqlite3"
        sender = Mock(return_value={"defect": True, "usage": {"input_tokens": 200, "output_tokens": 20}})
        with closing(sqlite3.connect(db)) as connection:
            journal = Journal(connection, "digest")
            journal.call("one", "terra", sender)
            with self.assertRaises(RuntimeError):
                journal.call("two", "luna", Mock(side_effect=RuntimeError("interruption")))
            resumed = Journal(connection, "digest")
            self.assertTrue(resumed.call("one", "terra", sender)["defect"])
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
        body = {"answers": [{"name": "criteria", "type": "refusal"}]}
        self.assertEqual(providers.parse_probability(body)["error"], "refusal")

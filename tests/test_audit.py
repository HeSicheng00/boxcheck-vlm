import unittest
from io import BytesIO

from PIL import Image

from boxcheck import (
    AdapterError, CheckKind, CheckStatus, Decision, Detection, FailureKind, Frame,
    InputValidationError, MockAdapter, ModelConfig, ProjectRules, ReportStatus, audit_frame,
)


class RecordingAdapter(MockAdapter):
    def __init__(self, outcomes=None):
        super().__init__(outcomes)
        self.tasks = []

    def decide(self, task):
        self.tasks.append(task)
        return super().decide(task)


class AuditTests(unittest.TestCase):
    def setUp(self):
        image = Image.new("RGB", (100, 80), "white")
        buffer = BytesIO()
        image.save(buffer, format="JPEG")
        self.frame = Frame("s-1", buffer.getvalue())
        self.rules = ProjectRules(frozenset({"rectangle"}))
        self.config = ModelConfig("mock", "unit-test", {"threshold": 0.8})
        self.detection = Detection("a", "unknown", [0.2, 2.5, 10.1, 19.2])

    def run_audit(self, detections, adapter):
        return audit_frame(self.frame, detections, self.rules, self.config, adapter=adapter)

    def test_individual_tasks_attach_crops_rules_and_numbers(self):
        evidence = {"p_yes": 0.49, "reason": "Partly occluded."}
        adapter = RecordingAdapter({(CheckKind.BOX_FIT, "a"): Decision(CheckStatus.REVIEW, evidence)})
        report = self.run_audit([self.detection, Detection("b", "rectangle", (85, 62, 100, 80))], adapter)

        self.assertEqual(report.status, ReportStatus.COMPLETE)
        self.assertEqual((report.frame_id, report.provider, report.model_id), ("s-1", "mock", "unit-test"))
        self.assertEqual(report.detections[0].detection.bbox, tuple(self.detection.bbox))
        self.assertEqual(report.detections[0].checks[0].evidence, evidence)
        self.assertEqual(report.detections[0].checks[0].status, CheckStatus.REVIEW)
        expected_checks = [CheckKind.BOX_FIT, CheckKind.BACKGROUND, CheckKind.LABEL]
        self.assertEqual([task.kind for task in adapter.tasks], expected_checks * 2 + [CheckKind.MISSED_DETECTION])
        self.assertEqual(adapter.tasks[2].detection.label, "unknown")
        self.assertEqual(adapter.tasks[2].detection.detection_id, "a")
        self.assertIs(adapter.tasks[2].model_config, self.config)
        self.assertIs(adapter.tasks[2].rules, self.rules)
        self.assertEqual(adapter.tasks[0].crop_bbox, (0, 2, 11, 20))
        self.assertEqual(adapter.tasks[3].crop_bbox, (2, 2, 17, 20))
        with Image.open(BytesIO(adapter.tasks[0].image_bytes)) as crop:
            self.assertEqual((crop.format, crop.size), ("PNG", (13, 22)))
        with Image.open(BytesIO(adapter.tasks[3].image_bytes)) as crop:
            self.assertEqual(crop.size, (17, 20))
        whole_frame = adapter.tasks[-1]
        self.assertEqual([(item.number, item.detection_id) for item in whole_frame.numbered_detections], [(1, "a"), (2, "b")])
        self.assertIsNone(whole_frame.crop_bbox)
        with Image.open(BytesIO(whole_frame.image_bytes)) as overlay:
            self.assertEqual((overlay.format, overlay.size), ("PNG", (100, 80)))
            self.assertEqual(overlay.getpixel((99, 79)), (0, 229, 255))
            self.assertEqual(overlay.getpixel((85, 61)), (0, 229, 255))

    def test_empty_frame_sends_original_bytes_once(self):
        adapter = RecordingAdapter()
        report = self.run_audit([], adapter)
        self.assertEqual(report.detections, ())
        self.assertEqual(report.status, ReportStatus.COMPLETE)
        self.assertEqual(len(adapter.tasks), 1)
        self.assertEqual(adapter.tasks[0].kind, CheckKind.MISSED_DETECTION)
        self.assertEqual(adapter.tasks[0].image_bytes, self.frame.image_bytes)
        self.assertEqual(adapter.tasks[0].numbered_detections, ())

    def test_invalid_input_never_calls_adapter(self):
        invalid_boxes = [
            None, (1, 2, 3), ("1", 2, 3, 4), (True, 2, 3, 4),
            (1, 2, float("nan"), 4), (1, 2, 3, float("inf")),
            (-1, 2, 3, 4), (1, 2, 101, 4), (1, 2, 3, 81), (1, 2, 1, 4), (1, 4, 3, 2),
        ]
        adapter = RecordingAdapter()
        for bounds in invalid_boxes:
            with self.subTest(bounds=bounds), self.assertRaises(InputValidationError):
                self.run_audit([self.detection, Detection("b", "rectangle", bounds)], adapter)
        with self.assertRaises(InputValidationError):
            self.run_audit([self.detection, self.detection], adapter)
        for image_bytes in (b"invalid", self.frame.image_bytes[:64]):
            with self.assertRaises(InputValidationError):
                audit_frame(Frame("bad", image_bytes), [], self.rules, self.config, adapter=adapter)
        with self.assertRaises(InputValidationError):
            audit_frame(self.frame, [], self.rules, ModelConfig("other", "unit-test"), adapter=adapter)
        self.assertEqual(adapter.tasks, [])

    def test_failed_items_preserve_other_verdicts(self):
        class FailingAdapter(RecordingAdapter):
            def decide(self, task):
                super().decide(task)
                if task.kind == CheckKind.BOX_FIT:
                    raise TimeoutError("Simulated timeout")
                if task.kind == CheckKind.BACKGROUND:
                    raise AdapterError(FailureKind.REFUSAL, "Simulated refusal")
                if task.kind == CheckKind.LABEL:
                    return {"status": "ambiguous"}
                return Decision(CheckStatus.DEFECT, {"reason": "A target lacks a box."})

        adapter = FailingAdapter()
        report = self.run_audit([self.detection], adapter)
        self.assertEqual(report.status, ReportStatus.PARTIAL)
        self.assertEqual(len(adapter.tasks), 4)
        self.assertEqual([check.status for check in report.detections[0].checks], [CheckStatus.FAILED] * 3)
        self.assertEqual(
            [check.failure.kind for check in report.detections[0].checks],
            [FailureKind.TIMEOUT, FailureKind.REFUSAL, FailureKind.INVALID_RESPONSE],
        )
        self.assertEqual(report.missed_detection.status, CheckStatus.DEFECT)
        self.assertEqual(report.missed_detection.evidence, {"reason": "A target lacks a box."})

    def test_no_valid_verdicts_means_frame_failed(self):
        class MissingAdapter(RecordingAdapter):
            def decide(self, task):
                super().decide(task)
                return None

        adapter = MissingAdapter()
        report = self.run_audit([self.detection], adapter)
        self.assertEqual(report.status, ReportStatus.FAILED)
        self.assertEqual(len(adapter.tasks), 4)
        self.assertEqual(report.missed_detection.failure.kind, FailureKind.MISSING_RESULT)
        empty_report = self.run_audit([], adapter)
        self.assertEqual(empty_report.status, ReportStatus.FAILED)


if __name__ == "__main__":
    unittest.main()

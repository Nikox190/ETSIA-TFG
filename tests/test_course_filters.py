from __future__ import annotations

# Pruebas de inferencia de curso academico desde texto, fecha y manifiesto.

import json
import unittest
from datetime import date
from pathlib import Path

from rag_app.course_filters import (
    current_academic_course,
    extract_academic_course,
    infer_course_filter,
    infer_requested_course_filter,
    shift_academic_course,
)


class CourseFilterTests(unittest.TestCase):
    def test_extracts_explicit_academic_course(self) -> None:
        self.assertEqual(extract_academic_course("guia 2025-2026 de robotica"), "2025-2026")
        self.assertEqual(extract_academic_course("curso 2025/2026"), "2025-2026")

    def test_infers_current_course_from_phrase(self) -> None:
        inferred = infer_course_filter(
            "que dice la guia este curso sobre evaluacion",
            today=date(2026, 4, 26),
        )
        self.assertEqual(inferred, "2025-2026")
        self.assertEqual(current_academic_course(today=date(2026, 10, 1)), "2026-2027")

    def test_defaults_to_current_course_when_question_is_unspecified(self) -> None:
        inferred = infer_course_filter(
            "que evaluacion continua hay en robotica",
            today=date(2026, 4, 26),
        )
        self.assertEqual(inferred, "2025-2026")

    def test_infers_previous_course_from_relative_phrase(self) -> None:
        inferred = infer_course_filter(
            "cuando se realizo el examen de mates i el curso anterior",
            today=date(2026, 4, 26),
        )

        self.assertEqual(inferred, "2024-2025")

    def test_requested_course_is_none_when_question_is_unspecified(self) -> None:
        self.assertIsNone(
            infer_requested_course_filter(
                "que evaluacion continua hay en robotica",
                today=date(2026, 4, 26),
            )
        )

    def test_shifts_academic_course_labels(self) -> None:
        self.assertEqual(shift_academic_course("2025/2026", -1), "2024-2025")

    def test_infers_latest_course_from_manifest(self) -> None:
        manifest_path = Path("tests") / "_tmp_manifest_for_course_filters.json"
        try:
            manifest_path.write_text(
                json.dumps(
                    {
                        "courses": [
                            {"curso_academico": "2023-2024"},
                            {"curso_academico": "2025-2026"},
                            {"curso_academico": "2024-2025"},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            inferred = infer_course_filter("dime el ultimo curso de robotica", manifest_path=manifest_path)
            self.assertEqual(inferred, "2025-2026")
        finally:
            if manifest_path.exists():
                manifest_path.unlink()


if __name__ == "__main__":
    unittest.main()

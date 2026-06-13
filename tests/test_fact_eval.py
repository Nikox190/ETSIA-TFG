from __future__ import annotations

import unittest
from pathlib import Path

from rag_app.fact_eval import (
    ExpectedCase,
    ExpectedFact,
    QuestionItem,
    build_summary,
    classify_score,
    load_expected_cases,
    load_question_items,
    match_fact,
    normalize_for_match,
    score_facts,
    validate_expected_cases,
)


class FactEvalTests(unittest.TestCase):
    def test_normalize_repairs_mojibake_accents_and_spacing(self) -> None:
        self.assertEqual(
            normalize_for_match("TecnologÃ­a   MecÃ¡nica"),
            "tecnologia mecanica",
        )

    def test_match_fact_accepts_patterns_after_normalization(self) -> None:
        fact = ExpectedFact(
            id="subject",
            description="Subject match",
            patterns=("Matemáticas I",),
        )

        result = match_fact(fact, "La respuesta habla de MATEMATICAS I.")

        self.assertTrue(result.found)
        self.assertEqual(result.matched_by, "pattern:Matemáticas I")

    def test_match_fact_accepts_regex(self) -> None:
        fact = ExpectedFact(
            id="date",
            description="Date match",
            regex=(r"\b\d{1,2}[/-]\d{1,2}[/-]20\d{2}\b",),
        )

        result = match_fact(fact, "El examen es el 12/06/2026.")

        self.assertTrue(result.found)
        self.assertEqual(result.matched_by, r"regex:\b\d{1,2}[/-]\d{1,2}[/-]20\d{2}\b")

    def test_score_facts_separates_answer_and_support(self) -> None:
        facts = [
            ExpectedFact(id="answer_only", description="Answer", patterns=("bases de datos",)),
            ExpectedFact(id="support_only", description="Support", patterns=("aula 12",)),
        ]

        matches = score_facts(
            facts,
            answer_text="Bases de Datos se imparte esta semana.",
            support_text="Fuente oficial: aula 12.",
        )

        self.assertTrue(matches[0].answer_found)
        self.assertFalse(matches[0].support_found)
        self.assertFalse(matches[1].answer_found)
        self.assertTrue(matches[1].support_found)

    def test_support_does_not_use_question_text(self) -> None:
        fact = ExpectedFact(id="question_echo", description="Question echo", patterns=("bases de datos",))

        matches = score_facts(
            [fact],
            answer_text="No hay informacion suficiente.",
            support_text="",
        )

        self.assertFalse(matches[0].answer_found)
        self.assertFalse(matches[0].support_found)

    def test_classify_score_thresholds(self) -> None:
        self.assertEqual(classify_score(0.85), "correct")
        self.assertEqual(classify_score(0.50), "partial")
        self.assertEqual(classify_score(0.49), "incorrect")

    def test_expected_file_is_aligned_with_questions_test(self) -> None:
        questions = load_question_items(Path("data/real_eval/questionsTest.txt"))
        cases = load_expected_cases(Path("data/real_eval/questionsTest.expected.json"))

        validate_expected_cases(questions, cases)

        self.assertEqual(len(questions), 40)
        self.assertEqual(len(cases), 40)

    def test_validate_expected_cases_rejects_missing_facts(self) -> None:
        questions = [QuestionItem(index=1, section="S", question="q")]
        cases = [ExpectedCase(id="c", section="S", question="q", expected_facts=())]

        with self.assertRaisesRegex(ValueError, "expected_facts"):
            validate_expected_cases(questions, cases)

    def test_build_summary_aggregates_scores(self) -> None:
        from rag_app.fact_eval import FactEvalResult

        results = [
            FactEvalResult(
                case_id="a",
                section="S",
                question="q1",
                expected_facts_total=2,
                answer_hits=2,
                support_hits=1,
                answer_score=1.0,
                support_score=0.5,
                classification="correct",
                answer="",
                support_text="",
                sources_count=1,
                tools=[],
                coverage_status="complete",
                answer_status="deterministic",
                llm_final_used_fallback=False,
                llm_final_failure_reason=None,
                used_fallback=False,
                failure_reason=None,
                warnings=[],
            ),
            FactEvalResult(
                case_id="b",
                section="S",
                question="q2",
                expected_facts_total=2,
                answer_hits=1,
                support_hits=2,
                answer_score=0.5,
                support_score=1.0,
                classification="partial",
                answer="",
                support_text="",
                sources_count=1,
                tools=[],
                coverage_status="complete",
                answer_status="deterministic",
                llm_final_used_fallback=True,
                llm_final_failure_reason="offline",
                used_fallback=False,
                failure_reason=None,
                warnings=[],
            ),
        ]

        summary = build_summary(results)

        self.assertEqual(summary["cases_total"], 2)
        self.assertEqual(summary["answer_score_avg"], 0.75)
        self.assertEqual(summary["support_score_avg"], 0.75)
        self.assertEqual(summary["correct_count"], 1)
        self.assertEqual(summary["partial_count"], 1)
        self.assertEqual(summary["llm_final_fallbacks"], 1)


if __name__ == "__main__":
    unittest.main()

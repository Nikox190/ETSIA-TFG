from __future__ import annotations

# Pruebas de planificacion y ejecucion de consultas tabulares.

import unittest
from unittest.mock import patch

from database.connection import RowDict
from rag_app.tabular import TabularQueryPlan, TabularRetriever, _apply_academic_course_filter


class _Cursor:
    def __init__(self, rows):
        self._rows = rows

    def fetchone(self):
        return self._rows[0] if self._rows else None

    def fetchall(self):
        return self._rows


class _Connection:
    def __init__(self) -> None:
        self.calls = []

    def execute(self, sql, params=()):
        self.calls.append((sql, params))
        if "FROM lotes" in sql:
            return _Cursor([RowDict({"curso_lote": "2025/2026"})])
        return _Cursor([])

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return None


class TabularRetrieverMysqlContractTests(unittest.TestCase):
    def test_retriever_opens_mysql_connection_without_path_contract(self) -> None:
        connection = _Connection()
        with patch("rag_app.tabular.connect_tabular_db", return_value=connection):
            retriever = TabularRetriever()
            result = retriever.retrieve("cual es el curso academico mas reciente")

        self.assertEqual(result[0].rows[0]["curso_lote"], "2025/2026")
        self.assertTrue(connection.calls)

    def test_academic_course_filter_does_not_override_explicit_course(self) -> None:
        plan = TabularQueryPlan("list_subjects", "Asignaturas", titulacion_nombre="Grado X")

        filtered = _apply_academic_course_filter(plan, "2024-2025")

        self.assertEqual(filtered.academic_course, "2024/2025")

        explicit = TabularQueryPlan(
            "list_subjects",
            "Asignaturas",
            titulacion_nombre="Grado X",
            academic_course="2023/2024",
        )
        unchanged = _apply_academic_course_filter(explicit, "2024-2025")

        self.assertEqual(unchanged.academic_course, "2023/2024")

    def test_extracts_course_level_from_count_wording(self) -> None:
        retriever = TabularRetriever()

        first = retriever._plan_query("cuantas asignaturas tiene primero en el grado en ingenieria informatica")
        second = retriever._plan_query("cuantas asignaturas tiene segundo en el grado en ingenieria forestal y del medio natural")

        self.assertEqual(first.intent, "count_subjects")
        self.assertEqual(first.course_level, "1")
        self.assertEqual(second.intent, "count_subjects")
        self.assertEqual(second.course_level, "2")

    def test_cleans_related_subject_topic_from_degree_tail(self) -> None:
        retriever = TabularRetriever()

        cases = {
            "que asignaturas relacionadas con programacion hay en el grado en ingenieria informatica": "programacion",
            "que asignaturas relacionadas con impacto ambiental hay en el grado en ingenieria forestal y del medio natural": "impacto ambiental",
            "que asignaturas relacionadas con geologia hay en el grado de ingenieria en explotacion de minas y recursos energeticos": "geologia",
        }

        for question, expected in cases.items():
            with self.subTest(question=question):
                plan = retriever._plan_query(question)

                self.assertEqual(plan.intent, "list_subjects")
                self.assertEqual(plan.subject_phrase, expected)

    def test_cleans_filtered_titulacion_phrase(self) -> None:
        retriever = TabularRetriever()

        plan = retriever._plan_query("que titulaciones relacionadas con minas puedo consultar")

        self.assertEqual(plan.intent, "list_titulaciones")
        self.assertEqual(plan.titulacion_phrase, "minas")

    def test_schedule_ranking_rejects_weak_subject_matches(self) -> None:
        retriever = TabularRetriever()
        rows = [
            RowDict({"asignatura": "Maquinaria Minera", "titulacion": "Grado de Ingenieria en Explotacion de Minas"}),
            RowDict({"asignatura": "Yacimientos, Minerales y Petrologia", "titulacion": "Grado de Ingenieria en Explotacion de Minas"}),
        ]

        ranked = retriever._rank_subject_rows(rows, "fundamentos geologicos ingenieria", "asignatura")

        self.assertEqual(ranked, [])

    def test_schedule_ranking_accepts_strong_subject_matches(self) -> None:
        retriever = TabularRetriever()
        rows = [
            RowDict({"asignatura": "Fundamentos Geologicos de la Ingenieria"}),
            RowDict({"asignatura": "Maquinaria Minera"}),
        ]

        ranked = retriever._rank_subject_rows(rows, "fundamentos geologicos ingenieria", "asignatura")

        self.assertEqual(ranked[0]["asignatura"], "Fundamentos Geologicos de la Ingenieria")

    def test_exam_listing_filters_do_not_become_subject_phrase(self) -> None:
        retriever = TabularRetriever()

        cases = [
            "que examenes de junio hay en primero del grado en ingenieria informatica",
            "lista las fechas de examenes del primer cuatrimestre de primero del grado en ingenieria informatica",
            "lista los examenes de primera convocatoria de segundo curso del grado en ingenieria forestal y del medio natural",
        ]

        for question in cases:
            with self.subTest(question=question):
                plan = retriever._plan_query(question)

                self.assertEqual(plan.intent, "subject_exams")
                self.assertTrue(plan.course_level)
                self.assertTrue(plan.calendar_cuatrimestre or plan.convocatoria_hint)
                self.assertTrue(plan.subject_phrase is None or plan.subject_phrase in {"primero", "segundo"})

    def test_exam_july_uses_month_filter_not_subject_match(self) -> None:
        retriever = TabularRetriever()

        plan = retriever._plan_query("que examenes de julio hay en primero del grado en ingenieria informatica")

        self.assertEqual(plan.intent, "subject_exams")
        self.assertEqual(plan.convocatoria_hint, "Julio")
        self.assertEqual(plan.course_level, "1")

    def test_calendar_plans_structured_queries(self) -> None:
        retriever = TabularRetriever()

        closure = retriever._plan_query("que fecha de cierre de actas hay para la convocatoria de noviembre")
        tfe = retriever._plan_query("que plazos de tfe hay este curso")
        count = retriever._plan_query("cuantos dias lectivos hay los jueves en el segundo cuatrimestre")
        no_lectivos = retriever._plan_query("lista los dias no lectivos de diciembre")
        festivos = retriever._plan_query("que festivos caen en viernes este curso")
        especiales = retriever._plan_query("que dias especiales hay en el segundo cuatrimestre")
        overview = retriever._plan_query("que informacion de calendario hay para mayo")

        self.assertEqual(closure.intent, "calendar_closure")
        self.assertEqual(closure.calendar_convocatoria, "nov")
        self.assertEqual(tfe.intent, "calendar_tfe")
        self.assertEqual(count.intent, "calendar_day_count")
        self.assertEqual(count.calendar_day_code, "J")
        self.assertEqual(count.calendar_cuatrimestre, 2)
        self.assertEqual(no_lectivos.intent, "calendar_special_days")
        self.assertEqual(no_lectivos.calendar_special_kind, "no_lectivos")
        self.assertEqual(no_lectivos.calendar_month, 12)
        self.assertEqual(festivos.intent, "calendar_special_days")
        self.assertEqual(festivos.calendar_special_kind, "festivos")
        self.assertEqual(festivos.calendar_day_code, "V")
        self.assertEqual(especiales.intent, "calendar_special_days")
        self.assertEqual(especiales.calendar_cuatrimestre, 2)
        self.assertEqual(overview.intent, "calendar_overview")
        self.assertEqual(overview.calendar_month, 5)

    def test_calendar_special_days_sql_escapes_percent_patterns(self) -> None:
        retriever = TabularRetriever()
        connection = _Connection()
        plan = TabularQueryPlan(
            "calendar_special_days",
            "Dias festivos",
            academic_course="2025/2026",
            calendar_month=10,
            calendar_day_code="V",
            calendar_special_kind="festivos",
        )

        retriever._search_calendar_special_days(connection, plan, limit=10)

        sql, params = connection.calls[-1]
        self.assertIn("LIKE 'Octubre %%'", sql)
        self.assertIn("cd.dia_semana_codigo = ?", sql)
        self.assertEqual(params, ("2025/2026", 10, "V", 10))


if __name__ == "__main__":
    unittest.main()

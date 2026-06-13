from __future__ import annotations

# Pruebas del router heuristico entre consultas tabulares, semanticas e hibridas.

import unittest

from rag_app.router import route_question


class RouterTests(unittest.TestCase):
    def test_routes_semantic_question(self) -> None:
        decision = route_question("que dice la guia sobre evaluacion continua en robotica")

        self.assertEqual(decision.route, "semantic")
        self.assertGreater(decision.semantic_score, decision.tabular_score)

    def test_routes_tabular_question(self) -> None:
        decision = route_question("que examenes hay de fundamentos de analisis de algoritmos")

        self.assertEqual(decision.route, "tabular")
        self.assertGreater(decision.tabular_score, decision.semantic_score)

    def test_routes_hybrid_question(self) -> None:
        decision = route_question("dame informacion de robotica y su evaluacion")

        self.assertEqual(decision.route, "hybrid")
        self.assertGreaterEqual(decision.confidence, 0.55)

    def test_routes_subject_listing_question_to_tabular(self) -> None:
        decision = route_question("que asignaturas de primero tiene el grado en ingenieria mecanica")

        self.assertEqual(decision.route, "tabular")
        self.assertGreater(decision.tabular_score, decision.semantic_score)

    def test_routes_degree_listing_question_to_tabular(self) -> None:
        decision = route_question("que titulaciones hay en la base actual")

        self.assertEqual(decision.route, "tabular")
        self.assertGreater(decision.tabular_score, decision.semantic_score)

    def test_routes_how_is_subject_evaluated_to_semantic(self) -> None:
        decision = route_question("como se evalua matematicas i en el curso 2025-2026")

        self.assertEqual(decision.route, "semantic")
        self.assertGreater(decision.semantic_score, decision.tabular_score)

    def test_routes_minimum_grade_question_to_semantic(self) -> None:
        decision = route_question("que nota minima hace falta en el examen de teoria de matematicas i")

        self.assertEqual(decision.route, "semantic")
        self.assertGreater(decision.semantic_score, decision.tabular_score)

    def test_routes_practice_weight_question_to_semantic(self) -> None:
        decision = route_question("que peso tienen las practicas en matematicas i")

        self.assertEqual(decision.route, "semantic")
        self.assertGreater(decision.semantic_score, decision.tabular_score)

    def test_routes_exam_date_question_to_tabular(self) -> None:
        decision = route_question("cuando es la primera convocatoria de fisica i en ingenieria minera")

        self.assertEqual(decision.route, "tabular")
        self.assertGreater(decision.tabular_score, decision.semantic_score)

    def test_routes_exam_listing_with_degree_name_containing_y_to_tabular(self) -> None:
        decision = route_question(
            "lista los examenes de primera convocatoria de segundo curso del grado en ingenieria forestal y del medio natural"
        )

        self.assertEqual(decision.route, "tabular")
        self.assertGreater(decision.tabular_score, decision.semantic_score)

    def test_routes_complex_exam_date_listing_to_tabular(self) -> None:
        decision = route_question(
            "lista las fechas de examenes del segundo cuatrimestre de primero del grado en ingenieria informatica"
        )

        self.assertEqual(decision.route, "tabular")
        self.assertGreater(decision.tabular_score, decision.semantic_score)

    def test_routes_how_to_pass_question_to_semantic(self) -> None:
        decision = route_question("como apruebo mates i")

        self.assertEqual(decision.route, "semantic")
        self.assertGreater(decision.semantic_score, decision.tabular_score)

    def test_routes_classroom_plus_evaluation_question_to_hybrid(self) -> None:
        decision = route_question("en que aula se da prevencion de riesgos laborales y como se evalua")

        self.assertEqual(decision.route, "hybrid")
        self.assertGreater(decision.tabular_score, 0)
        self.assertGreater(decision.semantic_score, 0)

    def test_routes_guide_competencies_to_semantic_despite_subject_name(self) -> None:
        decision = route_question("que competencias tiene bases de datos en ingenieria informatica")

        self.assertEqual(decision.route, "semantic")
        self.assertGreater(decision.semantic_score, decision.tabular_score)

    def test_routes_guide_practices_to_semantic_despite_hay(self) -> None:
        decision = route_question("que practicas hay en botanica forestal dendrologia")

        self.assertEqual(decision.route, "semantic")
        self.assertGreater(decision.semantic_score, decision.tabular_score)

    def test_routes_guide_convocatoria_to_semantic_despite_danger_word(self) -> None:
        decision = route_question("que dice la guia sobre convocatoria ii en matematicas i")

        self.assertEqual(decision.route, "semantic")
        self.assertGreater(decision.semantic_score, decision.tabular_score)

    def test_routes_real_classroom_question_to_tabular(self) -> None:
        decision = route_question(
            "en que aula se da prevencion de riesgos laborales en el doble grado mecanica y minas"
        )

        self.assertEqual(decision.route, "tabular")
        self.assertGreater(decision.tabular_score, decision.semantic_score)

    def test_routes_real_subject_count_question_to_tabular(self) -> None:
        decision = route_question("cuantas asignaturas tiene primero del grado en ingenieria forestal y del medio natural")

        self.assertEqual(decision.route, "tabular")
        self.assertGreater(decision.tabular_score, decision.semantic_score)

    def test_routes_normativa_question_to_semantic(self) -> None:
        decision = route_question("cual es la normativa de evaluacion")

        self.assertEqual(decision.route, "semantic")
        self.assertGreater(decision.semantic_score, decision.tabular_score)

    def test_routes_deadline_question_to_semantic(self) -> None:
        decision = route_question("que plazo tengo para matricula en 2025-2026")

        self.assertEqual(decision.route, "semantic")
        self.assertGreater(decision.semantic_score, decision.tabular_score)

    def test_routes_deadline_question_without_word_plazo_to_semantic(self) -> None:
        decision = route_question(
            "en 2025-2026 cuando se puede pedir el cambio de grupo por compensacion de grupos"
        )

        self.assertEqual(decision.route, "semantic")
        self.assertGreater(decision.semantic_score, decision.tabular_score)

    def test_routes_institutional_policy_question_to_semantic(self) -> None:
        decision = route_question("que organos de gobierno tiene la Escuela Tecnica Superior de Ingenieria")

        self.assertEqual(decision.route, "semantic")
        self.assertGreater(decision.semantic_score, decision.tabular_score)

    def test_routes_guide_procedure_question_to_semantic(self) -> None:
        decision = route_question("quien disena el formato de las guias docentes y donde deben entregarse")

        self.assertEqual(decision.route, "semantic")
        self.assertGreater(decision.semantic_score, decision.tabular_score)

    def test_routes_exam_incidents_policy_question_to_semantic(self) -> None:
        decision = route_question("en que casos se puede solicitar un examen de incidencias")

        self.assertEqual(decision.route, "semantic")
        self.assertGreater(decision.semantic_score, decision.tabular_score)


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

# Pruebas de respuestas directas para saludos, alcance y ayuda del asistente.

import unittest

from rag_app.basic_answers import answer_basic_question


class BasicAnswersTests(unittest.TestCase):
    def test_answers_assistant_identity_questions(self) -> None:
        answer = answer_basic_question("Que eres tu?")

        self.assertIsNotNone(answer)
        assert answer is not None
        self.assertEqual(answer.intent, "assistant_identity")
        self.assertIn("asistente académico", answer.text)
        self.assertIn("ETSI", answer.text)

    def test_answers_etsi_question(self) -> None:
        answer = answer_basic_question("Que es la ETSI?")

        self.assertIsNotNone(answer)
        assert answer is not None
        self.assertEqual(answer.intent, "etsi_basic")
        self.assertIn("Escuela Técnica Superior de Ingeniería", answer.text)

    def test_answers_scope_question(self) -> None:
        answer = answer_basic_question("A que tipo de informacion puedes responder?")

        self.assertIsNotNone(answer)
        assert answer is not None
        self.assertEqual(answer.intent, "assistant_scope")
        self.assertIn("horarios", answer.text)
        self.assertIn("guías docentes", answer.text)

    def test_answers_usage_help_question(self) -> None:
        answer = answer_basic_question("Como te uso?")

        self.assertIsNotNone(answer)
        assert answer is not None
        self.assertEqual(answer.intent, "usage_help")
        self.assertIn("lenguaje natural", answer.text)

    def test_answers_data_limit_question(self) -> None:
        answer = answer_basic_question("Que haces si no sabes la respuesta?")

        self.assertIsNotNone(answer)
        assert answer is not None
        self.assertEqual(answer.intent, "data_limits")
        self.assertIn("te lo diré claramente", answer.text)

    def test_answers_ambiguity_question(self) -> None:
        answer = answer_basic_question("Por que me pides titulacion?")

        self.assertIsNotNone(answer)
        assert answer is not None
        self.assertEqual(answer.intent, "ambiguity_help")
        self.assertIn("evita mezclar", answer.text)

    def test_answers_source_question(self) -> None:
        answer = answer_basic_question("De donde sacas la informacion?")

        self.assertIsNotNone(answer)
        assert answer is not None
        self.assertEqual(answer.intent, "source_help")
        self.assertIn("base académica cargada", answer.text)

    def test_answers_general_assistant_real_eval_section(self) -> None:
        expected_intents = {
            "que eres tu": "assistant_identity",
            "que es la etsi": "etsi_basic",
            "que tipo de informacion puedes responder": "assistant_scope",
            "que titulaciones puedo consultar en la etsi": "degree_capability",
            "puedes ayudarme con horarios examenes y guias docentes": "usage_help",
            "como debo preguntar para que me des una respuesta precisa": "usage_help",
            "que informacion puedes darme sobre una asignatura": "assistant_scope",
        }

        for question, intent in expected_intents.items():
            with self.subTest(question=question):
                answer = answer_basic_question(question)

                self.assertIsNotNone(answer)
                assert answer is not None
                self.assertEqual(answer.intent, intent)
                self.assertNotIn("No encuentro informacion suficiente", answer.text)

    def test_usage_help_mentions_precision_filters(self) -> None:
        answer = answer_basic_question("como debo preguntar para que me des una respuesta precisa")

        self.assertIsNotNone(answer)
        assert answer is not None
        self.assertIn("asignatura", answer.text)
        self.assertIn("titulacion", answer.text)
        self.assertIn("curso academico", answer.text)
        self.assertIn("convocatoria", answer.text)
        self.assertIn("cuatrimestre", answer.text)
        self.assertIn("aspecto", answer.text)

    def test_degree_capability_points_to_exact_listing_question(self) -> None:
        answer = answer_basic_question("que titulaciones puedo consultar en la etsi")

        self.assertIsNotNone(answer)
        assert answer is not None
        self.assertIn("titulaciones disponibles", answer.text)
        self.assertIn("que titulaciones hay en la etsi", answer.text)

    def test_does_not_intercept_exact_degree_listing(self) -> None:
        answer = answer_basic_question("que titulaciones hay en la etsi")

        self.assertIsNone(answer)

    def test_does_not_intercept_filtered_degree_listing(self) -> None:
        answer = answer_basic_question("que titulaciones relacionadas con minas puedo consultar")

        self.assertIsNone(answer)

    def test_does_not_intercept_academic_query(self) -> None:
        answer = answer_basic_question("en que aula se da prevencion de riesgos laborales y como se evalua")

        self.assertIsNone(answer)

    def test_does_not_intercept_etsi_policy_query_starting_with_que_estructura(self) -> None:
        answer = answer_basic_question(
            "Que estructura de coordinacion docente establece la ETSI para los titulos oficiales de Grado?"
        )

        self.assertIsNone(answer)


if __name__ == "__main__":
    unittest.main()

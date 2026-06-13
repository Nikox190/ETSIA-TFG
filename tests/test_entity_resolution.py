from __future__ import annotations

import unittest

from rag_app.entity_resolution import CatalogIndex, EntityResolver
from rag_app.entity_resolution.models import CatalogSubject


def _resolver() -> EntityResolver:
    catalog = CatalogIndex(
        degrees=(
            "Grado en Ingenieria Informatica (2010)",
            "Grado en Ingenieria Mecanica",
            "Grado en Ingenieria Forestal y del Medio Natural",
            "Master Universitario en Ingenieria Informatica (Plan 2023)",
            "Grado de Ingenieria en Explotacion de Minas y Recursos Energeticos",
            "Doble Grado en Ingenieria Mecanica y Grado de Ingenieria en Explotacion de Minas y Recursos Energeticos",
        ),
        subjects=(
            CatalogSubject("606010101", "Fundamentos de Programacion", "Grado en Ingenieria Informatica (2010)", "2025-2026"),
            CatalogSubject("606010103", "Tecnologia de Computadores", "Grado en Ingenieria Informatica (2010)", "2025-2026"),
            CatalogSubject("606010108", "Fundamentos de Computadores", "Grado en Ingenieria Informatica (2010)", "2025-2026"),
            CatalogSubject("606010202", "Bases de Datos", "Grado en Ingenieria Informatica (2010)", "2025-2026"),
            CatalogSubject("606010208", "Inteligencia Artificial", "Grado en Ingenieria Informatica (2010)", "2025-2026"),
            CatalogSubject("606010224", "Computadores Comerciales", "Grado en Ingenieria Informatica (2010)", "2025-2026"),
            CatalogSubject("606010230", "Sistemas Programables", "Grado en Ingenieria Informatica (2010)", "2025-2026"),
            CatalogSubject("1230403", "Computacion Inteligente", "Master Universitario en Ingenieria Informatica (Plan 2023)", "2025-2026"),
            CatalogSubject("606410101", "Matematicas I", "Grado en Ingenieria Mecanica", "2025-2026"),
            CatalogSubject("606410102", "Fisica I", "Grado en Ingenieria Mecanica", "2025-2026"),
            CatalogSubject(
                "606510202",
                "Botanica Forestal. Dendrologia",
                "Grado en Ingenieria Forestal y del Medio Natural",
                "2025-2026",
            ),
            CatalogSubject(
                "606510106",
                "Estadistica e Informatica",
                "Grado en Ingenieria Forestal y del Medio Natural",
                "2025-2026",
            ),
            CatalogSubject(
                "606810101",
                "Fundamentos Geologicos de la Ingenieria",
                "Grado de Ingenieria en Explotacion de Minas y Recursos Energeticos",
                "2025-2026",
            ),
            CatalogSubject(
                "606810102",
                "Expresion Grafica I",
                "Grado de Ingenieria en Explotacion de Minas y Recursos Energeticos",
                "2025-2026",
            ),
            CatalogSubject(
                "606810221",
                "Explotacion de Recursos Energeticos",
                "Grado de Ingenieria en Explotacion de Minas y Recursos Energeticos",
                "2025-2026",
            ),
            CatalogSubject(
                "606810209",
                "Legislacion y Tramitacion de Proyectos Mineros",
                "Grado de Ingenieria en Explotacion de Minas y Recursos Energeticos",
                "2025-2026",
            ),
            CatalogSubject(
                "606810310",
                "Proyectos",
                "Grado de Ingenieria en Explotacion de Minas y Recursos Energeticos",
                "2025-2026",
            ),
            CatalogSubject(
                "609021236",
                "Prevencion de Riesgos Laborales",
                "Doble Grado en Ingenieria Mecanica y Grado de Ingenieria en Explotacion de Minas y Recursos Energeticos",
                "2025-2026",
            ),
        ),
    )
    return EntityResolver(catalog)


class EntityResolutionTests(unittest.TestCase):
    def test_long_degree_does_not_contaminate_subject(self) -> None:
        resolved = _resolver().resolve(
            "que horario tiene fundamentos geologicos de la ingenieria en el grado de ingenieria en explotacion de minas y recursos energeticos"
        )

        self.assertEqual(resolved.entity_status, "matched")
        self.assertEqual(resolved.selected_candidates()[0].nombre, "Fundamentos Geologicos de la Ingenieria")

    def test_geologia_topic_does_not_select_explotacion(self) -> None:
        resolved = _resolver().resolve(
            "que asignaturas relacionadas con geologia hay en el grado de ingenieria en explotacion de minas y recursos energeticos"
        )

        self.assertEqual(resolved.entity_status, "topic_only")
        self.assertEqual(resolved.selected_candidates(), ())
        self.assertEqual(resolved.topics[0].normalized, "geologia")

    def test_matlab_usage_question_is_topic_not_subject(self) -> None:
        resolved = _resolver().resolve("busca las asignaturas que usan matlab y dime en que guia aparece")

        self.assertEqual(resolved.entity_status, "topic_only")
        self.assertEqual(resolved.selected_candidates(), ())
        self.assertEqual(resolved.topics[0].normalized, "matlab")

    def test_short_geologia_specific_alias_resolves_geologicos(self) -> None:
        resolved = _resolver().resolve(
            "examen de geologia en el grado de ingenieria en explotacion de minas y recursos energeticos"
        )

        self.assertEqual(resolved.entity_status, "matched")
        self.assertEqual(resolved.selected_candidates()[0].nombre, "Fundamentos Geologicos de la Ingenieria")

    def test_expersion_grafica_i_keeps_suffix_and_degree(self) -> None:
        resolved = _resolver().resolve(
            "en que aula se imparte expresion grafica i en el grado de ingenieria en explotacion de minas y recursos energeticos"
        )

        self.assertEqual(resolved.entity_status, "matched")
        self.assertEqual(resolved.selected_candidates()[0].nombre, "Expresion Grafica I")

    def test_prl_resolves_double_degree_subject(self) -> None:
        resolved = _resolver().resolve(
            "en que aula se da prevencion de riesgos laborales en el doble grado en ingenieria mecanica y grado de ingenieria en explotacion de minas y recursos energeticos"
        )

        self.assertEqual(resolved.entity_status, "matched")
        self.assertEqual(resolved.selected_candidates()[0].nombre, "Prevencion de Riesgos Laborales")

    def test_multi_entity_question_returns_two_subjects(self) -> None:
        resolved = _resolver().resolve(
            "compara las competencias de bases de datos e inteligencia artificial en el grado en ingenieria informatica"
        )

        self.assertEqual(resolved.entity_status, "matched")
        self.assertEqual(
            [item.nombre for item in resolved.selected_candidates()],
            ["Bases de Datos", "Inteligencia Artificial"],
        )

    def test_historical_phrase_does_not_contaminate_subject(self) -> None:
        resolved = _resolver().resolve(
            "como ha evolucionado la evaluacion de bases de datos en el grado en ingenieria informatica desde el primer curso almacenado"
        )

        self.assertEqual(resolved.entity_status, "matched")
        self.assertEqual(resolved.selected_candidates()[0].nombre, "Bases de Datos")
        unresolved = [item.normalized for item in resolved.unresolved_mentions]
        self.assertNotIn("bases datos desde primer curso almacenado", unresolved)

    def test_available_courses_phrase_does_not_contaminate_subject(self) -> None:
        resolved = _resolver().resolve(
            "compara el horario de fundamentos geologicos de la ingenieria en el grado de ingenieria en explotacion de minas y recursos energeticos en los cursos disponibles"
        )

        self.assertEqual(resolved.entity_status, "matched")
        self.assertEqual(resolved.selected_candidates()[0].nombre, "Fundamentos Geologicos de la Ingenieria")

    def test_explicit_academic_years_are_not_unresolved_subjects(self) -> None:
        resolved = _resolver().resolve(
            "compara la evaluacion de bases de datos en el grado en ingenieria informatica entre 2023-2024 y 2025-2026"
        )

        self.assertEqual(resolved.entity_status, "matched")
        self.assertEqual(resolved.selected_candidates()[0].nombre, "Bases de Datos")
        unresolved = [item.normalized for item in resolved.unresolved_mentions]
        self.assertNotIn("2023-2024", unresolved)
        self.assertNotIn("2025-2026", unresolved)

    def test_guias_docentes_plural_resolves_subject(self) -> None:
        resolved = _resolver().resolve(
            "compara las guias docentes de bases de datos en el grado en ingenieria informatica entre todos los cursos disponibles"
        )

        self.assertEqual(resolved.entity_status, "matched")
        self.assertEqual(resolved.selected_candidates()[0].nombre, "Bases de Datos")

    def test_historical_wrappers_resolve_exact_subjects(self) -> None:
        cases = [
            (
                "compara la bibliografia basica de matematicas i entre todos los cursos disponibles en el grado en ingenieria mecanica",
                "606410101",
            ),
            (
                "como ha evolucionado la bibliografia recomendada de fisica i desde el primer curso almacenado en el grado en ingenieria mecanica",
                "606410102",
            ),
            (
                "compara la metodologia docente de bases de datos entre todos los cursos disponibles en el grado en ingenieria informatica",
                "606010202",
            ),
            (
                "compara las convocatorias de tecnologia de computadores entre todos los cursos disponibles en el grado en ingenieria informatica",
                "606010103",
            ),
            (
                "que ha cambiado en bases de datos entre 2023 2024 y 2025 2026 en profesorado evaluacion y bibliografia",
                "606010202",
            ),
        ]

        for question, expected_code in cases:
            with self.subTest(question=question):
                resolved = _resolver().resolve(question)
                self.assertEqual(resolved.entity_status, "matched")
                self.assertEqual(resolved.selected_candidates()[0].codigo, expected_code)

    def test_para_template_resolves_tecnologia_de_computadores_in_grade(self) -> None:
        resolved = _resolver().resolve(
            "para Tecnologia de computadores en el grado en ingenieria informatica, dame examen horario y criterios de evaluacion"
        )

        self.assertEqual(resolved.entity_status, "matched")
        selected = resolved.selected_candidates()[0]
        self.assertEqual(selected.codigo, "606010103")
        self.assertEqual(selected.nombre, "Tecnologia de Computadores")
        self.assertEqual(selected.titulacion_nombre, "Grado en Ingenieria Informatica (2010)")

    def test_professors_imparten_template_resolves_subject(self) -> None:
        resolved = _resolver().resolve(
            "que profesores imparten Tecnologia de Computadores en el grado en ingenieria informatica"
        )

        self.assertEqual(resolved.entity_status, "matched")
        self.assertEqual(resolved.selected_candidates()[0].codigo, "606010103")

    def test_professors_impartieron_template_resolves_subject(self) -> None:
        resolved = _resolver().resolve(
            "que profesores impartieron bases de datos en el grado en ingenieria informatica en todos los cursos disponibles"
        )

        self.assertEqual(resolved.entity_status, "matched")
        self.assertEqual(resolved.selected_candidates()[0].codigo, "606010202")

    def test_quien_da_template_resolves_subject(self) -> None:
        resolved = _resolver().resolve("quien da Fisica I en el grado en ingenieria mecanica")

        self.assertEqual(resolved.entity_status, "matched")
        self.assertEqual(resolved.selected_candidates()[0].codigo, "606410102")

    def test_para_template_keeps_existing_fisica_i_resolution(self) -> None:
        resolved = _resolver().resolve(
            "para fisica i en el grado en ingenieria mecanica, dame examen horario y criterios de evaluacion"
        )

        self.assertEqual(resolved.entity_status, "matched")
        self.assertEqual(resolved.selected_candidates()[0].codigo, "606410102")

    def test_explicit_grade_informatica_does_not_select_master(self) -> None:
        resolved = _resolver().resolve("que asignaturas hay en el grado en ingenieria informatica")

        self.assertEqual(resolved.degree, "Grado en Ingenieria Informatica (2010)")

    def test_explicit_master_informatica_selects_master(self) -> None:
        resolved = _resolver().resolve("que asignaturas hay en el master universitario en ingenieria informatica")

        self.assertEqual(resolved.degree, "Master Universitario en Ingenieria Informatica (Plan 2023)")

    def test_para_template_preserves_meaningful_subject_tokens(self) -> None:
        cases = [
            (
                "para Sistemas Programables en el grado en ingenieria informatica, dame examen horario y criterios de evaluacion",
                "606010230",
            ),
            (
                "para Fundamentos de Computadores en el grado en ingenieria informatica, dame examen horario y criterios de evaluacion",
                "606010108",
            ),
            (
                "para Legislacion y Tramitacion de Proyectos Mineros en el grado de ingenieria en explotacion de minas y recursos energeticos, dame examen horario y criterios de evaluacion",
                "606810209",
            ),
        ]

        for question, expected_code in cases:
            with self.subTest(question=question):
                resolved = _resolver().resolve(question)
                self.assertEqual(resolved.entity_status, "matched")
                self.assertEqual(resolved.selected_candidates()[0].codigo, expected_code)

    def test_guide_noise_does_not_contaminate_subject_mentions(self) -> None:
        cases = [
            (
                "que dice la guia sobre uso de moviles en examenes de botanica forestal dendrologia en el grado en ingenieria forestal y del medio natural",
                "606510202",
            ),
            (
                "que condiciones pone estadistica e informatica en el grado en ingenieria forestal y del medio natural para hacer media entre partes",
                "606510106",
            ),
            (
                "que dice la guia de fundamentos geologicos de la ingenieria en el grado de ingenieria en explotacion de minas y recursos energeticos sobre practicas",
                "606810101",
            ),
            (
                "que competencias aparecen en legislacion y tramitacion de proyectos mineros en el grado de ingenieria en explotacion de minas y recursos energeticos",
                "606810209",
            ),
        ]

        for question, expected_code in cases:
            with self.subTest(question=question):
                resolved = _resolver().resolve(question)
                self.assertEqual(resolved.entity_status, "matched")
                self.assertEqual(resolved.selected_candidates()[0].codigo, expected_code)

    def test_long_subject_with_internal_conjunction_does_not_select_generic_subsubject(self) -> None:
        resolved = _resolver().resolve(
            "que profesores imparten legislacion y tramitacion de proyectos mineros en el grado de ingenieria en explotacion de minas y recursos energeticos"
        )

        selected = resolved.selected_candidates()
        self.assertEqual(resolved.entity_status, "matched")
        self.assertEqual([item.codigo for item in selected], ["606810209"])

    def test_hybrid_wrappers_do_not_contaminate_subject_mentions(self) -> None:
        cases = [
            (
                "dame una respuesta corta sobre prevencion de riesgos laborales en el doble grado en ingenieria mecanica y grado de ingenieria en explotacion de minas y recursos energeticos con aula y forma de evaluacion",
                "609021236",
            ),
            (
                "quiero una respuesta corta sobre bases de datos en el grado en ingenieria informatica con examen horario y sistema de evaluacion",
                "606010202",
            ),
            (
                "resume para un alumno de primero del grado en ingenieria informatica los examenes del segundo cuatrimestre y como se evalua fundamentos de programacion",
                "606010101",
            ),
        ]

        for question, expected_code in cases:
            with self.subTest(question=question):
                resolved = _resolver().resolve(question)
                self.assertEqual(resolved.entity_status, "matched")
                self.assertEqual(resolved.selected_candidates()[0].codigo, expected_code)

    def test_ambiguous_subject_without_degree_requires_clarification(self) -> None:
        catalog = CatalogIndex(
            degrees=("Grado A", "Grado B"),
            subjects=(
                CatalogSubject("1", "Matematicas I", "Grado A", "2025-2026"),
                CatalogSubject("2", "Matematicas I", "Grado B", "2025-2026"),
            ),
        )

        resolved = EntityResolver(catalog).resolve("cuando es el examen de matematicas i")

        self.assertEqual(resolved.entity_status, "ambiguous")
        self.assertEqual(len(resolved.ambiguities[0].alternatives), 2)


if __name__ == "__main__":
    unittest.main()

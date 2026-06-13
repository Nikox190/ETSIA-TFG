from __future__ import annotations

# Casos sinteticos de benchmark para cubrir rutas tabulares, semanticas e hibridas.
# benchmark.py consume estas plantillas para generar una bateria reproducible
# de preguntas sobre asignaturas conocidas y medir regresiones del RAG.

from dataclasses import dataclass
from typing import Literal

from rag_app.course_filters import current_academic_course


ExpectedRoute = Literal["tabular", "semantic", "hybrid"]
BenchmarkCategory = Literal["tabular", "semantic", "hybrid", "ambiguous"]


@dataclass(slots=True, frozen=True)
class SubjectSeed:
    # Semilla academica reutilizada en plantillas tabulares/semanticas/hibridas.
    slug: str
    canonical_name: str
    canonical_name_ascii: str
    codigo: str | None
    titulacion_nombre: str
    titulacion_mention: str
    mention: str
    ambiguous_mention: str
    expected_keywords: list[str]


@dataclass(slots=True, frozen=True)
class BenchmarkCase:
    # Caso final puntuable: pregunta concreta + expectativas de ruta/filtros/keywords.
    case_id: str
    category: BenchmarkCategory
    difficulty: Literal["normal", "ambiguous"]
    question: str
    expected_route: ExpectedRoute
    expected_course: str
    expected_titulacion: str | None
    expected_codigo: str | None
    expected_keywords: list[str]
    notes: str


SEEDS: list[SubjectSeed] = [
    SubjectSeed(
        slug="robotica",
        canonical_name="Robótica",
        canonical_name_ascii="robotica",
        codigo="606010312",
        titulacion_nombre="Grado en Ingeniería Informática",
        titulacion_mention="ingenieria informatica",
        mention="robotica",
        ambiguous_mention="robots",
        expected_keywords=["robotica", "robot"],
    ),
    SubjectSeed(
        slug="ia",
        canonical_name="Inteligencia Artificial",
        canonical_name_ascii="inteligencia artificial",
        codigo="606010208",
        titulacion_nombre="Grado en Ingeniería Informática",
        titulacion_mention="informatica",
        mention="inteligencia artificial",
        ambiguous_mention="ia",
        expected_keywords=["inteligencia artificial", "ia"],
    ),
    SubjectSeed(
        slug="bdd",
        canonical_name="Bases de Datos",
        canonical_name_ascii="bases de datos",
        codigo="606010202",
        titulacion_nombre="Grado en Ingeniería Informática",
        titulacion_mention="ingenieria informatica",
        mention="bases de datos",
        ambiguous_mention="bdd",
        expected_keywords=["bases de datos", "bdd"],
    ),
    SubjectSeed(
        slug="arqui",
        canonical_name="Arquitectura de Computadores",
        canonical_name_ascii="arquitectura de computadores",
        codigo="606010209",
        titulacion_nombre="Grado en Ingeniería Informática",
        titulacion_mention="informatica",
        mention="arquitectura de computadores",
        ambiguous_mention="arqui de compus",
        expected_keywords=["arquitectura", "computadores"],
    ),
    SubjectSeed(
        slug="ml",
        canonical_name="Aprendizaje Automático",
        canonical_name_ascii="aprendizaje automatico",
        codigo="606010238",
        titulacion_nombre="Grado en Ingeniería Informática",
        titulacion_mention="ingenieria informatica",
        mention="aprendizaje automatico",
        ambiguous_mention="machine learning",
        expected_keywords=["aprendizaje", "automatico", "machine learning"],
    ),
    SubjectSeed(
        slug="mates",
        canonical_name="Matemáticas I",
        canonical_name_ascii="matematicas i",
        codigo=None,
        titulacion_nombre="Grado en Ingeniería Informática",
        titulacion_mention="ingenieria informatica",
        mention="matematicas i",
        ambiguous_mention="mates",
        expected_keywords=["matematicas", "mates"],
    ),
    SubjectSeed(
        slug="fisica",
        canonical_name="Física I",
        canonical_name_ascii="fisica i",
        codigo=None,
        titulacion_nombre="Grado en Ingeniería Informática",
        titulacion_mention="informatica",
        mention="fisica i",
        ambiguous_mention="fisica",
        expected_keywords=["fisica"],
    ),
    SubjectSeed(
        slug="redes",
        canonical_name="Administración y Gestión de Redes de Computadores",
        canonical_name_ascii="administracion y gestion de redes de computadores",
        codigo="606010228",
        titulacion_nombre="Grado en Ingeniería Informática",
        titulacion_mention="ingenieria informatica",
        mention="administracion y gestion de redes de computadores",
        ambiguous_mention="redes",
        expected_keywords=["redes", "computadores"],
    ),
    SubjectSeed(
        slug="calor",
        canonical_name="Calor y Frío Industrial",
        canonical_name_ascii="calor y frio industrial",
        codigo="606410305",
        titulacion_nombre="Grado en Ingeniería Mecánica",
        titulacion_mention="ingenieria mecanica",
        mention="calor y frio industrial",
        ambiguous_mention="calor y frio",
        expected_keywords=["calor", "frio"],
    ),
    SubjectSeed(
        slug="centrales",
        canonical_name="Centrales Eléctricas",
        canonical_name_ascii="centrales electricas",
        codigo="606310219",
        titulacion_nombre="Grado en Ingeniería Eléctrica",
        titulacion_mention="ingenieria electrica",
        mention="centrales electricas",
        ambiguous_mention="centrales",
        expected_keywords=["centrales", "electricas"],
    ),
]


def build_default_benchmark_cases() -> list[BenchmarkCase]:
    # Genera 100 casos cruzando semillas con plantillas de intencion.
    current_course = current_academic_course()
    cases: list[BenchmarkCase] = []

    tabular_templates = [
        ("tab-examen", "que examenes hay de {mention} en {titulacion_mention}", "tabular", "normal", "Consulta tabular de exámenes."),
        ("tab-horario", "cual es el horario de {mention} en {titulacion_mention}", "tabular", "normal", "Consulta tabular de horarios."),
        ("tab-creditos", "cuantos creditos tiene {mention} en {titulacion_mention}", "tabular", "normal", "Consulta tabular de créditos."),
    ]
    semantic_templates = [
        ("sem-eval", "que dice la guia sobre evaluacion continua en {mention} de {titulacion_mention}", "semantic", "normal", "Consulta semántica sobre evaluación."),
        ("sem-biblio", "cual es la bibliografia de {mention} en {titulacion_mention}", "semantic", "normal", "Consulta semántica sobre bibliografía."),
        ("sem-comp", "que competencias tiene {mention} para {titulacion_mention}", "semantic", "normal", "Consulta semántica sobre competencias."),
    ]
    hybrid_templates = [
        ("hyb-info-eval", "dame informacion de {mention} en {titulacion_mention} y su evaluacion", "hybrid", "normal", "Consulta híbrida información + evaluación."),
        ("hyb-resumen", "resumeme {mention}: horario y guia en {titulacion_mention}", "hybrid", "normal", "Consulta híbrida horario + guía."),
    ]
    ambiguous_templates = [
        ("amb-sem", "que dice la guia de {ambiguous_mention} este curso", "semantic", "ambiguous", "Consulta ambigua semántica con alias de usuario."),
        ("amb-tab", "que examen hay de {ambiguous_mention} este curso", "tabular", "ambiguous", "Consulta ambigua tabular con alias de usuario."),
    ]

    for seed in SEEDS:
        for template_id, template, route, difficulty, notes in tabular_templates:
            cases.append(
                _make_case(
                    seed=seed,
                    template_id=template_id,
                    template=template,
                    category="tabular",
                    expected_route=route,
                    difficulty=difficulty,
                    current_course=current_course,
                    notes=notes,
                )
            )
        for template_id, template, route, difficulty, notes in semantic_templates:
            cases.append(
                _make_case(
                    seed=seed,
                    template_id=template_id,
                    template=template,
                    category="semantic",
                    expected_route=route,
                    difficulty=difficulty,
                    current_course=current_course,
                    notes=notes,
                )
            )
        for template_id, template, route, difficulty, notes in hybrid_templates:
            cases.append(
                _make_case(
                    seed=seed,
                    template_id=template_id,
                    template=template,
                    category="hybrid",
                    expected_route=route,
                    difficulty=difficulty,
                    current_course=current_course,
                    notes=notes,
                )
            )
        for template_id, template, route, difficulty, notes in ambiguous_templates:
            cases.append(
                _make_case(
                    seed=seed,
                    template_id=template_id,
                    template=template,
                    category="ambiguous",
                    expected_route=route,
                    difficulty=difficulty,
                    current_course=current_course,
                    notes=notes,
                )
            )

    assert len(cases) == 100, f"Se esperaban 100 casos y hay {len(cases)}"
    return cases


def _make_case(
    *,
    seed: SubjectSeed,
    template_id: str,
    template: str,
    category: BenchmarkCategory,
    expected_route: ExpectedRoute,
    difficulty: Literal["normal", "ambiguous"],
    current_course: str,
    notes: str,
) -> BenchmarkCase:
    # Rellena una plantilla con una semilla y conserva expectativas para scoring.
    question = template.format(
        mention=seed.mention,
        ambiguous_mention=seed.ambiguous_mention,
        titulacion_mention=seed.titulacion_mention,
    )
    return BenchmarkCase(
        case_id=f"{category}-{seed.slug}-{template_id}",
        category=category,
        difficulty=difficulty,
        question=question,
        expected_route=expected_route,
        expected_course=current_course,
        expected_titulacion=seed.titulacion_nombre,
        expected_codigo=seed.codigo if "ambiguous" != difficulty and seed.codigo and category != "semantic" and template_id == "tab-creditos" else None,
        expected_keywords=list(dict.fromkeys([seed.canonical_name_ascii, *seed.expected_keywords])),
        notes=notes,
    )

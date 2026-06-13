from __future__ import annotations

# Evaluacion factual de la bateria reducida de preguntas reales.
# Mide solo dos valores: exactitud de respuesta y soporte en evidencias.

import argparse
import json
import re
import unicodedata
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from rag_app.config import (
    DEFAULT_CHROMA_COLLECTION,
    DEFAULT_CHROMA_PERSIST_DIR,
    DEFAULT_LLM_BASE_URL,
    DEFAULT_LLM_KEEP_ALIVE,
    DEFAULT_LLM_MAX_CONTEXT_CHARS,
    DEFAULT_LLM_MODEL,
    DEFAULT_LLM_PROVIDER,
    DEFAULT_LLM_TIMEOUT_SECONDS,
)
from rag_app.embeddings import default_embedding_spec, resolve_embedding_spec
from rag_app.llm import OllamaConfig
from rag_app.query_engine import AcademicQueryEngine, EngineRequest
from rag_app.query_engine.models import Evidence, EngineResponse


DEFAULT_QUESTIONS_PATH = Path("data/real_eval/questionsTest.txt")
DEFAULT_EXPECTED_PATH = Path("data/real_eval/questionsTest.expected.json")
DEFAULT_OUTPUT_ROOT = Path("data/real_eval")
DEFAULT_TFG_REPORT_PATH = Path("docs/evaluacion_rag_tfg.md")
CORRECT_THRESHOLD = 0.85
PARTIAL_THRESHOLD = 0.50


@dataclass(slots=True, frozen=True)
class QuestionItem:
    index: int
    section: str
    question: str


@dataclass(slots=True, frozen=True)
class ExpectedFact:
    id: str
    description: str
    patterns: tuple[str, ...] = ()
    regex: tuple[str, ...] = ()


@dataclass(slots=True, frozen=True)
class ExpectedCase:
    id: str
    section: str
    question: str
    expected_facts: tuple[ExpectedFact, ...]


@dataclass(slots=True, frozen=True)
class FactMatch:
    fact_id: str
    description: str
    answer_found: bool
    support_found: bool
    answer_match: str | None = None
    support_match: str | None = None


@dataclass(slots=True, frozen=True)
class FactEvalResult:
    case_id: str
    section: str
    question: str
    expected_facts_total: int
    answer_hits: int
    support_hits: int
    answer_score: float
    support_score: float
    classification: str
    answer: str
    support_text: str
    sources_count: int
    tools: list[str]
    coverage_status: str
    answer_status: str
    llm_final_used_fallback: bool
    llm_final_failure_reason: str | None
    used_fallback: bool
    failure_reason: str | None
    warnings: list[str]
    fact_matches: list[FactMatch] = field(default_factory=list)


def parse_args() -> argparse.Namespace:
    default_spec = default_embedding_spec()
    parser = argparse.ArgumentParser(description="Evalua facts esperados sobre questionsTest.txt.")
    parser.add_argument("--questions-file", default=str(DEFAULT_QUESTIONS_PATH))
    parser.add_argument("--expected-file", default=str(DEFAULT_EXPECTED_PATH))
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--tfg-report", default=str(DEFAULT_TFG_REPORT_PATH))
    parser.add_argument("--no-tfg-report", action="store_true")
    parser.add_argument("--max-cases", type=int, default=None)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--tabular-limit", type=int, default=25)
    parser.add_argument("--persist-dir", default=str(DEFAULT_CHROMA_PERSIST_DIR))
    parser.add_argument("--collection", default=DEFAULT_CHROMA_COLLECTION)
    parser.add_argument(
        "--include-final-llm",
        action="store_true",
        help="Evalua la respuesta final visible generada por LLM.",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=5,
        help="Muestra progreso cada N casos.",
    )
    parser.add_argument(
        "--embedding-provider",
        default=default_spec.provider,
        choices=("sentence_transformer", "local_hash"),
    )
    parser.add_argument("--embedding-model", default=default_spec.model_name)
    parser.add_argument("--embedding-dimensions", type=int, default=default_spec.dimensions)
    parser.add_argument("--embedding-version", default=default_spec.version)
    parser.add_argument("--embedding-batch-size", type=int, default=default_spec.batch_size)
    parser.add_argument("--llm-provider", default=DEFAULT_LLM_PROVIDER, choices=("ollama",))
    parser.add_argument("--llm-model", default=DEFAULT_LLM_MODEL)
    parser.add_argument("--llm-base-url", default=DEFAULT_LLM_BASE_URL)
    parser.add_argument("--llm-timeout", type=float, default=DEFAULT_LLM_TIMEOUT_SECONDS)
    parser.add_argument("--llm-keep-alive", default=DEFAULT_LLM_KEEP_ALIVE)
    parser.add_argument("--llm-max-context-chars", type=int, default=DEFAULT_LLM_MAX_CONTEXT_CHARS)
    return parser.parse_args()


def load_question_items(path: Path) -> list[QuestionItem]:
    items: list[QuestionItem] = []
    section = "Sin seccion"
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("#"):
            title = line.lstrip("#").strip()
            if title and not title.lower().startswith("bateria"):
                section = title
            continue
        items.append(QuestionItem(index=len(items) + 1, section=section, question=line))
    return items


def load_expected_cases(path: Path) -> list[ExpectedCase]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    raw_cases = payload.get("cases")
    if not isinstance(raw_cases, list):
        raise ValueError("El archivo de esperados debe contener una lista `cases`.")
    cases: list[ExpectedCase] = []
    for raw_case in raw_cases:
        facts = []
        for raw_fact in raw_case.get("expected_facts", []):
            facts.append(
                ExpectedFact(
                    id=str(raw_fact["id"]),
                    description=str(raw_fact.get("description") or raw_fact["id"]),
                    patterns=tuple(str(item) for item in raw_fact.get("patterns", [])),
                    regex=tuple(str(item) for item in raw_fact.get("regex", [])),
                )
            )
        cases.append(
            ExpectedCase(
                id=str(raw_case["id"]),
                section=str(raw_case["section"]),
                question=str(raw_case["question"]),
                expected_facts=tuple(facts),
            )
        )
    return cases


def validate_expected_cases(question_items: list[QuestionItem], cases: list[ExpectedCase]) -> None:
    if len(question_items) != len(cases):
        raise ValueError(
            f"La bateria tiene {len(question_items)} preguntas, pero el JSON esperado tiene {len(cases)} casos."
        )
    for item, case in zip(question_items, cases):
        if normalize_for_match(item.question) != normalize_for_match(case.question):
            raise ValueError(
                f"Pregunta desalineada en {case.id}: txt=`{item.question}`, expected=`{case.question}`."
            )
        if normalize_for_match(item.section) != normalize_for_match(case.section):
            raise ValueError(
                f"Seccion desalineada en {case.id}: txt=`{item.section}`, expected=`{case.section}`."
            )
        if not case.expected_facts:
            raise ValueError(f"El caso {case.id} no contiene expected_facts.")
        for fact in case.expected_facts:
            if not fact.patterns and not fact.regex:
                raise ValueError(f"El hecho {case.id}/{fact.id} no contiene patterns ni regex.")


def run_fact_eval(
    *,
    cases: list[ExpectedCase],
    persist_dir: Path,
    collection: str,
    top_k: int,
    tabular_limit: int,
    include_final_llm: bool,
    progress_every: int,
    embedding_provider: str,
    embedding_model: str,
    embedding_dimensions: int,
    embedding_version: str,
    embedding_batch_size: int,
    llm_provider: str,
    llm_model: str,
    llm_base_url: str,
    llm_timeout: float,
    llm_keep_alive: str,
    llm_max_context_chars: int,
) -> list[FactEvalResult]:
    if llm_provider != "ollama":
        raise ValueError(f"Proveedor LLM no soportado: {llm_provider}")
    embedding_spec = resolve_embedding_spec(
        provider=embedding_provider,
        model_name=embedding_model,
        dimensions=embedding_dimensions,
        version=embedding_version,
        batch_size=embedding_batch_size,
    )
    engine = AcademicQueryEngine(
        chroma_persist_dir=persist_dir,
        chroma_collection=collection,
        embedding_spec=embedding_spec,
        llm_config=OllamaConfig(
            model=llm_model,
            base_url=llm_base_url,
            timeout_seconds=llm_timeout,
            keep_alive=llm_keep_alive,
        ),
    )

    results: list[FactEvalResult] = []
    total = len(cases)
    print(
        f"[fact_eval] Inicio: {total} preguntas, final_llm={'on' if include_final_llm else 'off'}, modelo={llm_model}",
        flush=True,
    )
    for index, case in enumerate(cases, start=1):
        response = engine.answer(
            EngineRequest(
                question=case.question,
                use_llm=True,
                use_final_llm=include_final_llm,
                semantic_top_k=top_k,
                tabular_limit=tabular_limit,
                llm_max_context_chars=llm_max_context_chars,
            )
        )
        result = score_response(case, response)
        results.append(result)
        if progress_every > 0 and (index == 1 or index == total or index % progress_every == 0):
            print(
                f"[fact_eval] {index}/{total} {case.id} "
                f"answer={result.answer_score:.2f} support={result.support_score:.2f} "
                f"class={result.classification}",
                flush=True,
            )
    return results


def score_response(case: ExpectedCase, response: EngineResponse) -> FactEvalResult:
    answer_text = response.answer or response.deterministic_answer or ""
    support_text = build_support_text(response.sources)
    matches = score_facts(case.expected_facts, answer_text=answer_text, support_text=support_text)
    total = len(matches)
    answer_hits = sum(1 for item in matches if item.answer_found)
    support_hits = sum(1 for item in matches if item.support_found)
    answer_score = round(answer_hits / total, 4) if total else 0.0
    support_score = round(support_hits / total, 4) if total else 0.0
    return FactEvalResult(
        case_id=case.id,
        section=case.section,
        question=case.question,
        expected_facts_total=total,
        answer_hits=answer_hits,
        support_hits=support_hits,
        answer_score=answer_score,
        support_score=support_score,
        classification=classify_score(answer_score),
        answer=answer_text,
        support_text=support_text,
        sources_count=len(response.sources),
        tools=[item.step.tool for item in response.steps],
        coverage_status=response.coverage.status,
        answer_status=response.answer_status,
        llm_final_used_fallback=response.llm_final_used_fallback,
        llm_final_failure_reason=response.llm_final_failure_reason,
        used_fallback=response.used_fallback,
        failure_reason=response.failure_reason,
        warnings=list(response.warnings),
        fact_matches=matches,
    )


def score_facts(
    facts: tuple[ExpectedFact, ...] | list[ExpectedFact],
    *,
    answer_text: str,
    support_text: str,
) -> list[FactMatch]:
    return [
        FactMatch(
            fact_id=fact.id,
            description=fact.description,
            answer_found=(answer := match_fact(fact, answer_text)).found,
            support_found=(support := match_fact(fact, support_text)).found,
            answer_match=answer.matched_by,
            support_match=support.matched_by,
        )
        for fact in facts
    ]


@dataclass(slots=True, frozen=True)
class _SingleMatch:
    found: bool
    matched_by: str | None = None


def match_fact(fact: ExpectedFact, text: str) -> _SingleMatch:
    haystack = normalize_for_match(text)
    for pattern in fact.patterns:
        normalized_pattern = normalize_for_match(pattern)
        if normalized_pattern and normalized_pattern in haystack:
            return _SingleMatch(True, f"pattern:{pattern}")
    for pattern in fact.regex:
        try:
            if re.search(pattern, haystack, flags=re.IGNORECASE):
                return _SingleMatch(True, f"regex:{pattern}")
        except re.error as exc:
            raise ValueError(f"Regex no valida en fact `{fact.id}`: {pattern}") from exc
    return _SingleMatch(False)


def normalize_for_match(value: str) -> str:
    repaired = repair_mojibake(str(value)).lower()
    normalized = unicodedata.normalize("NFKD", repaired)
    without_accents = "".join(char for char in normalized if not unicodedata.combining(char))
    cleaned = re.sub(r"[^a-z0-9%:/.-]+", " ", without_accents)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def repair_mojibake(value: str) -> str:
    replacements = {
        "Ã¡": "á",
        "Ã©": "é",
        "Ã­": "í",
        "Ã³": "ó",
        "Ãº": "ú",
        "Ã¼": "ü",
        "Ã±": "ñ",
        "Ã": "Á",
        "Ã‰": "É",
        "Ã": "Í",
        "Ã“": "Ó",
        "Ãš": "Ú",
        "Ãœ": "Ü",
        "Ã‘": "Ñ",
    }
    for bad, good in replacements.items():
        value = value.replace(bad, good)
    return value


def build_support_text(sources: tuple[Evidence, ...] | list[Evidence]) -> str:
    parts: list[str] = []
    for source in sources:
        parts.append(source.title)
        if source.text:
            parts.append(source.text)
        for row in source.rows:
            parts.append(" ".join(str(value) for value in row.values() if value is not None))
    return "\n".join(part for part in parts if part)


def classify_score(score: float) -> str:
    if score >= CORRECT_THRESHOLD:
        return "correct"
    if score >= PARTIAL_THRESHOLD:
        return "partial"
    return "incorrect"


def build_summary(results: list[FactEvalResult]) -> dict[str, Any]:
    by_section: dict[str, list[FactEvalResult]] = defaultdict(list)
    for result in results:
        by_section[result.section].append(result)
    return {
        "cases_total": len(results),
        "answer_score_avg": average(item.answer_score for item in results),
        "support_score_avg": average(item.support_score for item in results),
        "correct_count": sum(1 for item in results if item.classification == "correct"),
        "partial_count": sum(1 for item in results if item.classification == "partial"),
        "incorrect_count": sum(1 for item in results if item.classification == "incorrect"),
        "llm_final_fallbacks": sum(1 for item in results if item.llm_final_used_fallback),
        "by_section": {
            section: {
                "cases_total": len(items),
                "answer_score_avg": average(item.answer_score for item in items),
                "support_score_avg": average(item.support_score for item in items),
                "correct_count": sum(1 for item in items if item.classification == "correct"),
                "partial_count": sum(1 for item in items if item.classification == "partial"),
                "incorrect_count": sum(1 for item in items if item.classification == "incorrect"),
            }
            for section, items in sorted(by_section.items())
        },
    }


def average(values: Any) -> float:
    numbers = [float(value) for value in values]
    return round(sum(numbers) / len(numbers), 4) if numbers else 0.0


def write_outputs(
    *,
    output_root: Path,
    results: list[FactEvalResult],
    summary: dict[str, Any],
    tfg_report_path: Path | None,
) -> Path:
    run_dir = output_root / datetime.now().strftime("fact_eval_%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    results_path = run_dir / "fact_eval_results.jsonl"
    summary_path = run_dir / "fact_eval_summary.json"
    report_path = run_dir / "fact_eval_report.md"

    with results_path.open("w", encoding="utf-8", newline="\n") as handle:
        for result in results:
            handle.write(json.dumps(result_to_dict(result), ensure_ascii=False, sort_keys=True))
            handle.write("\n")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    report_path.write_text(build_run_markdown(results, summary), encoding="utf-8")
    if tfg_report_path is not None:
        tfg_report_path.parent.mkdir(parents=True, exist_ok=True)
        tfg_report_path.write_text(build_tfg_markdown(results, summary, run_dir), encoding="utf-8")
    return run_dir


def result_to_dict(result: FactEvalResult) -> dict[str, Any]:
    payload = asdict(result)
    payload["support_text"] = result.support_text[:6000]
    return payload


def build_run_markdown(results: list[FactEvalResult], summary: dict[str, Any]) -> str:
    lines = [
        "# Fact Eval - questionsTest",
        "",
        f"- Casos: {summary['cases_total']}",
        f"- Exactitud media: {summary['answer_score_avg']:.4f}",
        f"- Soporte medio: {summary['support_score_avg']:.4f}",
        f"- Correctas/parciales/incorrectas: {summary['correct_count']}/{summary['partial_count']}/{summary['incorrect_count']}",
        "",
        "## Casos",
        "",
    ]
    for result in results:
        lines.extend(
            [
                f"### {result.case_id} - {result.classification}",
                "",
                f"**Seccion:** {result.section}",
                "",
                f"**Pregunta:** {result.question}",
                "",
                f"**Exactitud:** {result.answer_score:.4f} ({result.answer_hits}/{result.expected_facts_total})",
                "",
                f"**Soporte:** {result.support_score:.4f} ({result.support_hits}/{result.expected_facts_total})",
                "",
                "**Hechos:**",
            ]
        )
        for match in result.fact_matches:
            lines.append(
                f"- {match.fact_id}: respuesta={'si' if match.answer_found else 'no'}, "
                f"soporte={'si' if match.support_found else 'no'} - {match.description}"
            )
        lines.extend(
            [
                "",
                "**Respuesta evaluada:**",
                "",
                "```text",
                result.answer.strip(),
                "```",
                "",
            ]
        )
    return "\n".join(lines).strip() + "\n"


def build_tfg_markdown(results: list[FactEvalResult], summary: dict[str, Any], run_dir: Path) -> str:
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        "# Evaluacion cuantitativa del sistema RAG",
        "",
        f"Documento generado el {timestamp}. La ejecucion usada como referencia esta en `{run_dir}`.",
        "",
        "## Objetivo",
        "",
        "La evaluacion mide si el asistente academico responde correctamente a una bateria fija de preguntas y si esas respuestas se apoyan en la evidencia recuperada por el sistema RAG. Para mantener el analisis claro y defendible en la memoria, se usan solo dos metricas principales.",
        "",
        "## Bateria evaluada",
        "",
        "La bateria procede de `data/real_eval/questionsTest.txt` y contiene 40 preguntas agrupadas por tipo: informacion general del asistente, titulaciones, asignaturas, conteos, horarios, examenes, calendario, normativa, guias docentes, profesorado, preguntas hibridas, alias, agregaciones y comparaciones historicas.",
        "",
        "Cada pregunta tiene una anotacion manual en `data/real_eval/questionsTest.expected.json`. La anotacion descompone la respuesta esperada en hechos comprobables mediante patrones de texto o expresiones regulares.",
        "",
        "## Metricas",
        "",
        "### Exactitud de respuesta",
        "",
        "Mide la proporcion de hechos esperados que aparecen en la respuesta final visible para el usuario.",
        "",
        "```text",
        "exactitud = hechos esperados encontrados en la respuesta / hechos esperados totales",
        "```",
        "",
        "### Soporte en evidencia",
        "",
        "Mide la proporcion de hechos esperados que aparecen en las fuentes recuperadas por el sistema. Para evitar falsos positivos, no se usa el contexto diagnostico completo ni la pregunta original: solo se inspeccionan titulos, textos y filas de `response.sources`.",
        "",
        "```text",
        "soporte = hechos esperados encontrados en fuentes recuperadas / hechos esperados totales",
        "```",
        "",
        "La interpretacion combinada es directa: si la exactitud y el soporte son altos, el sistema responde bien y con evidencia. Si el soporte es alto pero la exactitud baja, la recuperacion funciono pero la sintesis fallo. Si el soporte es bajo, el problema esta en recuperacion o cobertura de datos.",
        "",
        "## Ejemplo de anotacion",
        "",
        "```json",
        "{",
        '  "id": "qt_013",',
        '  "question": "cuando es el examen de bases de datos en el grado en ingenieria informatica",',
        '  "expected_facts": [',
        '    {"id": "asignatura", "patterns": ["bases de datos"]},',
        '    {"id": "fecha_examen", "regex": ["\\\\b\\\\d{1,2}[/-]\\\\d{1,2}[/-]\\\\d{4}\\\\b"]}',
        "  ]",
        "}",
        "```",
        "",
        "## Resultados finales",
        "",
        f"- Preguntas evaluadas: {summary['cases_total']}",
        f"- Exactitud media de respuesta: {summary['answer_score_avg']:.4f}",
        f"- Soporte medio en evidencia: {summary['support_score_avg']:.4f}",
        f"- Correctas: {summary['correct_count']}",
        f"- Parciales: {summary['partial_count']}",
        f"- Incorrectas: {summary['incorrect_count']}",
        f"- Fallbacks del LLM final: {summary['llm_final_fallbacks']}",
        "",
        "## Resultados por seccion",
        "",
        "| Seccion | Casos | Exactitud | Soporte | Correctas | Parciales | Incorrectas |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for section, values in summary["by_section"].items():
        lines.append(
            f"| {section} | {values['cases_total']} | {values['answer_score_avg']:.4f} | "
            f"{values['support_score_avg']:.4f} | {values['correct_count']} | "
            f"{values['partial_count']} | {values['incorrect_count']} |"
        )
    lines.extend(
        [
            "",
            "## Casos con menor puntuacion",
            "",
        ]
    )
    weakest = sorted(results, key=lambda item: (item.answer_score, item.support_score, item.case_id))[:8]
    for result in weakest:
        lines.extend(
            [
                f"### {result.case_id}: {result.question}",
                "",
                f"- Seccion: {result.section}",
                f"- Clasificacion: {result.classification}",
                f"- Exactitud: {result.answer_score:.4f} ({result.answer_hits}/{result.expected_facts_total})",
                f"- Soporte: {result.support_score:.4f} ({result.support_hits}/{result.expected_facts_total})",
                f"- Herramientas: {', '.join(result.tools) if result.tools else 'sin herramientas'}",
                "",
            ]
        )
    lines.extend(
        [
            "## Limitaciones",
            "",
            "La evaluacion depende de una anotacion manual de hechos esperados. Esto la hace transparente y reproducible, pero exige revisar periodicamente el JSON cuando cambian los datos academicos. Ademas, algunos hechos de guias docentes son textuales y pueden admitir formulaciones equivalentes; por eso se permiten patrones alternativos y expresiones regulares.",
            "",
            "## Mejoras futuras",
            "",
            "- Revisar manualmente los casos parciales e incorrectos.",
            "- Anadir pesos por hecho si se quiere distinguir hechos criticos de detalles secundarios.",
            "- Complementar esta evaluacion factual con revision humana o LLM-as-judge para respuestas largas de temario y metodologia.",
        ]
    )
    return "\n".join(lines).strip() + "\n"


def main() -> None:
    args = parse_args()
    question_items = load_question_items(Path(args.questions_file))
    expected_cases = load_expected_cases(Path(args.expected_file))
    validate_expected_cases(question_items, expected_cases)
    if args.max_cases is not None:
        expected_cases = expected_cases[: args.max_cases]
    results = run_fact_eval(
        cases=expected_cases,
        persist_dir=Path(args.persist_dir),
        collection=args.collection,
        top_k=args.top_k,
        tabular_limit=args.tabular_limit,
        include_final_llm=args.include_final_llm,
        progress_every=args.progress_every,
        embedding_provider=args.embedding_provider,
        embedding_model=args.embedding_model,
        embedding_dimensions=args.embedding_dimensions,
        embedding_version=args.embedding_version,
        embedding_batch_size=args.embedding_batch_size,
        llm_provider=args.llm_provider,
        llm_model=args.llm_model,
        llm_base_url=args.llm_base_url,
        llm_timeout=args.llm_timeout,
        llm_keep_alive=args.llm_keep_alive,
        llm_max_context_chars=args.llm_max_context_chars,
    )
    summary = build_summary(results)
    tfg_report_path = None if args.no_tfg_report else Path(args.tfg_report)
    run_dir = write_outputs(
        output_root=Path(args.output_root),
        results=results,
        summary=summary,
        tfg_report_path=tfg_report_path,
    )
    print(json.dumps({"run_dir": str(run_dir), "summary": summary}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

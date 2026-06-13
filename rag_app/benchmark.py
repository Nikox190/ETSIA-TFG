from __future__ import annotations

# Runner de benchmark del motor agente: ejecuta casos esperados y puntua
# herramientas, cobertura y presencia de palabras clave.
# A diferencia de real_eval.py, aqui las preguntas son sinteticas y tienen
# expectativas conocidas para detectar regresiones cuantitativas.

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from rag_app.benchmark_data import BenchmarkCase, build_default_benchmark_cases
from rag_app.config import (
    DEFAULT_CHROMA_COLLECTION,
    DEFAULT_CHROMA_PERSIST_DIR,
    DEFAULT_LLM_BASE_URL,
    DEFAULT_LLM_KEEP_ALIVE,
    DEFAULT_LLM_MAX_CONTEXT_CHARS,
    DEFAULT_LLM_MODEL,
    DEFAULT_LLM_PROVIDER,
    DEFAULT_LLM_TIMEOUT_SECONDS,
    DEFAULT_SEMANTIC_MANIFEST_PATH,
)
from rag_app.embeddings import default_embedding_spec, resolve_embedding_spec
from rag_app.llm import OllamaConfig
from rag_app.query_engine import AcademicQueryEngine, EngineRequest
from rag_app.query_engine.models import EngineResponse
from rag_app.text_utils import normalize_text


DEFAULT_OUTPUT_ROOT = Path("data/benchmarks")


@dataclass(slots=True, frozen=True)
class BenchmarkScore:
    # Puntuacion descompuesta para saber si falla routing, filtros, retrieval o respuesta.
    total: float
    route_score: float
    filter_score: float
    retrieval_score: float
    keyword_score: float


@dataclass(slots=True, frozen=True)
class BenchmarkResult:
    # Resultado por caso, serializado a JSONL para comparar ejecuciones.
    case_id: str
    category: str
    difficulty: str
    question: str
    expected_route: str
    actual_route: str
    expected_course: str | None
    actual_where: dict[str, Any] | None
    expected_titulacion: str | None
    expected_codigo: str | None
    score: BenchmarkScore
    passed: bool
    answer: str
    answer_mode: str
    semantic_filter_reasons: list[str]
    route_reasons: list[str]
    notes: str


def run_benchmark(
    *,
    persist_dir: Path,
    collection: str,
    manifest_path: Path,
    top_k: int,
    tabular_limit: int,
    output_root: Path,
    embedding_provider: str,
    embedding_model: str,
    embedding_dimensions: int,
    embedding_version: str,
    embedding_batch_size: int,
    max_cases: int | None,
    use_llm: bool,
    llm_provider: str,
    llm_model: str,
    llm_base_url: str,
    llm_timeout: float,
    llm_keep_alive: str,
    llm_max_context_chars: int,
) -> dict[str, Any]:
    # Ejecuta toda la bateria sobre AcademicQueryEngine.
    cases = build_default_benchmark_cases()
    if max_cases is not None:
        cases = cases[:max_cases]
    embedding_spec = resolve_embedding_spec(
        provider=embedding_provider,
        model_name=embedding_model,
        dimensions=embedding_dimensions,
        version=embedding_version,
        batch_size=embedding_batch_size,
    )
    if llm_provider != "ollama":
        raise ValueError(f"Proveedor LLM no soportado: {llm_provider}")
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

    run_dir = output_root / datetime.now().strftime("benchmark_%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)

    results: list[BenchmarkResult] = []
    for case in cases:
        response = engine.answer(
            EngineRequest(
                question=case.question,
                use_llm=use_llm,
                use_final_llm=use_llm,
                semantic_top_k=top_k,
                tabular_limit=tabular_limit,
            )
        )
        answer = response.answer
        answer_mode = response.plan.planner
        score = score_case(case, response, answer)
        tools = [item.step.tool for item in response.steps]
        actual_route = _tools_to_legacy_route(tools)
        results.append(
            BenchmarkResult(
                case_id=case.case_id,
                category=case.category,
                difficulty=case.difficulty,
                question=case.question,
                expected_route=case.expected_route,
                actual_route=actual_route,
                expected_course=case.expected_course,
                actual_where=None,
                expected_titulacion=case.expected_titulacion,
                expected_codigo=case.expected_codigo,
                score=score,
                passed=score.total >= 70.0,
                answer=answer,
                answer_mode=answer_mode,
                semantic_filter_reasons=[response.coverage.explanation],
                route_reasons=[f"complexity={response.plan.complexity}", f"tools={','.join(tools)}"],
                notes=case.notes,
            )
        )

    summary = build_summary(results)
    write_outputs(run_dir, cases, results, summary)
    return {
        "run_dir": str(run_dir),
        "summary": summary,
    }


def score_case(case: BenchmarkCase, response: EngineResponse, answer: str) -> BenchmarkScore:
    # Pesos conservados por compatibilidad: route=tipo de herramienta,
    # filter=cobertura, retrieval=fuentes, keywords=respuesta/evidencias.
    tools = [item.step.tool for item in response.steps]
    route_score = _score_route(case.expected_route, _tools_to_legacy_route(tools)) * 30.0
    filter_score = _score_coverage(response) * 20.0
    retrieval_score = _score_retrieval(response) * 25.0
    keyword_score = _score_keywords(case, response, answer) * 25.0
    total = round(route_score + filter_score + retrieval_score + keyword_score, 2)
    return BenchmarkScore(
        total=total,
        route_score=round(route_score, 2),
        filter_score=round(filter_score, 2),
        retrieval_score=round(retrieval_score, 2),
        keyword_score=round(keyword_score, 2),
    )


def build_summary(results: list[BenchmarkResult]) -> dict[str, Any]:
    # Agregados por categoria/ruta para ver donde se degrada el sistema.
    by_category: dict[str, list[float]] = defaultdict(list)
    by_route: dict[str, list[float]] = defaultdict(list)
    by_answer_mode: dict[str, int] = defaultdict(int)
    passed = 0
    totals = []
    for result in results:
        totals.append(result.score.total)
        by_category[result.category].append(result.score.total)
        by_route[result.actual_route].append(result.score.total)
        by_answer_mode[result.answer_mode] += 1
        if result.passed:
            passed += 1
    return {
        "cases_total": len(results),
        "cases_passed": passed,
        "pass_rate": round((passed / len(results)) * 100, 2) if results else 0.0,
        "score_avg": round(sum(totals) / len(totals), 2) if totals else 0.0,
        "score_min": round(min(totals), 2) if totals else 0.0,
        "score_max": round(max(totals), 2) if totals else 0.0,
        "by_category": {key: round(sum(values) / len(values), 2) for key, values in sorted(by_category.items())},
        "by_actual_route": {key: round(sum(values) / len(values), 2) for key, values in sorted(by_route.items())},
        "route_counter": dict(Counter(result.actual_route for result in results)),
        "answer_mode_counter": dict(sorted(by_answer_mode.items())),
    }


def write_outputs(
    run_dir: Path,
    cases: list[BenchmarkCase],
    results: list[BenchmarkResult],
    summary: dict[str, Any],
) -> None:
    # Guarda casos, resultados y resumen en una carpeta timestamped.
    cases_path = run_dir / "benchmark_cases.jsonl"
    results_path = run_dir / "benchmark_results.jsonl"
    summary_path = run_dir / "benchmark_summary.json"

    with cases_path.open("w", encoding="utf-8", newline="\n") as handle:
        for case in cases:
            handle.write(json.dumps(asdict(case), ensure_ascii=False, sort_keys=True))
            handle.write("\n")

    with results_path.open("w", encoding="utf-8", newline="\n") as handle:
        for result in results:
            payload = asdict(result)
            handle.write(json.dumps(payload, ensure_ascii=False, sort_keys=True))
            handle.write("\n")

    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


def _score_route(expected: str, actual: str) -> float:
    # Ruta hibrida cuenta como medio acierto cuando una ruta simple era esperada.
    if expected == actual:
        return 1.0
    if expected in {"tabular", "semantic"} and actual == "hybrid":
        return 0.5
    if expected == "hybrid" and actual in {"tabular", "semantic"}:
        return 0.5
    return 0.0


def _score_filters(case: BenchmarkCase, actual_where: dict[str, Any] | None) -> float:
    # Aplana el where Chroma para comparar curso/titulacion/codigo esperados.
    flat = _flatten_where(actual_where)
    score = 0.0
    parts = 0
    if case.expected_course:
        parts += 1
        if flat.get("curso_academico") == case.expected_course:
            score += 1.0
    if case.expected_titulacion:
        parts += 1
        if flat.get("titulacion_nombre") == case.expected_titulacion:
            score += 1.0
    if case.expected_codigo:
        parts += 1
        if flat.get("codigo_asignatura") == case.expected_codigo:
            score += 1.0
    if parts == 0:
        return 1.0
    return score / parts


def _score_coverage(response: EngineResponse) -> float:
    if response.coverage.status == "complete":
        return 1.0
    if response.coverage.status == "partial":
        return 0.6
    return 0.0


def _score_retrieval(response: EngineResponse) -> float:
    return 1.0 if response.sources else 0.0


def _score_keywords(case: BenchmarkCase, response: EngineResponse, answer: str) -> float:
    # Busca keywords tanto en respuesta como en contexto recuperado para no
    # penalizar del todo una mala redaccion si retrieval fue correcto.
    haystack = normalize_text(answer)
    for source in response.sources:
        haystack += "\n" + normalize_text(source.text)
        for row in source.rows:
            haystack += "\n" + normalize_text(" ".join(str(value) for value in row.values()))
    hits = sum(1 for keyword in case.expected_keywords if normalize_text(keyword) in haystack)
    return hits / len(case.expected_keywords) if case.expected_keywords else 1.0


def _tools_to_legacy_route(tools: list[str]) -> str:
    tabular = any(tool in {"search_subjects", "search_schedules", "search_exams", "search_calendar"} for tool in tools)
    semantic = any(tool in {"search_guides", "search_policy", "batch_search_guides"} for tool in tools)
    if tabular and semantic:
        return "hybrid"
    if tabular:
        return "tabular"
    if semantic:
        return "semantic"
    return "system"


def _flatten_where(where: dict[str, Any] | None) -> dict[str, str]:
    # Simplifica $and de Chroma a dict plano para scoring.
    if not where:
        return {}
    if "$and" in where:
        flat: dict[str, str] = {}
        for item in where["$and"]:
            if isinstance(item, dict):
                for key, value in item.items():
                    flat[key] = str(value)
        return flat
    return {key: str(value) for key, value in where.items()}


def parse_args() -> argparse.Namespace:
    default_spec = default_embedding_spec()
    parser = argparse.ArgumentParser(description="Ejecuta un benchmark de 100 preguntas sobre el RAG local.")
    parser.add_argument("--persist-dir", default=str(DEFAULT_CHROMA_PERSIST_DIR))
    parser.add_argument("--collection", default=DEFAULT_CHROMA_COLLECTION)
    parser.add_argument("--manifest", default=str(DEFAULT_SEMANTIC_MANIFEST_PATH))
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--tabular-limit", type=int, default=25)
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--max-cases", type=int, default=None, help="Limita el numero de casos para una pasada rapida.")
    parser.add_argument(
        "--embedding-provider",
        default=default_spec.provider,
        choices=("sentence_transformer", "local_hash"),
    )
    parser.add_argument("--embedding-model", default=default_spec.model_name)
    parser.add_argument("--embedding-dimensions", type=int, default=default_spec.dimensions)
    parser.add_argument("--embedding-version", default=default_spec.version)
    parser.add_argument("--embedding-batch-size", type=int, default=default_spec.batch_size)
    parser.add_argument("--use-llm", action="store_true")
    parser.add_argument("--llm-provider", default=DEFAULT_LLM_PROVIDER, choices=("ollama",))
    parser.add_argument("--llm-model", default=DEFAULT_LLM_MODEL)
    parser.add_argument("--llm-base-url", default=DEFAULT_LLM_BASE_URL)
    parser.add_argument("--llm-timeout", type=float, default=DEFAULT_LLM_TIMEOUT_SECONDS)
    parser.add_argument("--llm-keep-alive", default=DEFAULT_LLM_KEEP_ALIVE)
    parser.add_argument("--llm-max-context-chars", type=int, default=DEFAULT_LLM_MAX_CONTEXT_CHARS)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = run_benchmark(
        persist_dir=Path(args.persist_dir),
        collection=args.collection,
        manifest_path=Path(args.manifest),
        top_k=args.top_k,
        tabular_limit=args.tabular_limit,
        output_root=Path(args.output_root),
        embedding_provider=args.embedding_provider,
        embedding_model=args.embedding_model,
        embedding_dimensions=args.embedding_dimensions,
        embedding_version=args.embedding_version,
        embedding_batch_size=args.embedding_batch_size,
        max_cases=args.max_cases,
        use_llm=args.use_llm,
        llm_provider=args.llm_provider,
        llm_model=args.llm_model,
        llm_base_url=args.llm_base_url,
        llm_timeout=args.llm_timeout,
        llm_keep_alive=args.llm_keep_alive,
        llm_max_context_chars=args.llm_max_context_chars,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

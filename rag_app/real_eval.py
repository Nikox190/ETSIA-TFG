from __future__ import annotations

# Evaluador local de preguntas reales contra el motor agente.
# Produce salidas comparables para revisar plan, herramientas, cobertura y
# respuesta final.

import argparse
import json
import re
import unicodedata
from dataclasses import asdict, dataclass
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
    DEFAULT_SEMANTIC_MANIFEST_PATH,
)
from rag_app.embeddings import default_embedding_spec, resolve_embedding_spec
from rag_app.llm import OllamaConfig
from rag_app.query_engine import AcademicQueryEngine, EngineRequest


DEFAULT_OUTPUT_ROOT = Path("data/real_eval")
DEFAULT_QUESTIONS_PATH = Path("data/real_eval/questions.txt")


@dataclass(slots=True, frozen=True)
class EvaluationCase:
    # Caso evaluado con metadata del motor agente.
    case_id: str
    question: str
    answer: str
    deterministic_answer: str
    retrieved_context: str
    llm_final_answer: str | None
    llm_final_used_fallback: bool
    llm_final_failure_reason: str | None
    answer_status: str
    complexity: str
    planner: str
    tools: list[str]
    coverage_status: str
    coverage_explanation: str
    sources_count: int
    used_fallback: bool
    failure_reason: str | None
    warnings: list[str]


def parse_args() -> argparse.Namespace:
    default_spec = default_embedding_spec()
    parser = argparse.ArgumentParser(
        description="Compara preguntas reales en modo sin-llm y con-llm."
    )
    parser.add_argument(
        "--questions-file",
        default=str(DEFAULT_QUESTIONS_PATH),
        help="Archivo de texto con una pregunta por linea.",
    )
    parser.add_argument(
        "--question",
        action="append",
        default=[],
        help="Pregunta individual. Puede repetirse varias veces.",
    )
    parser.add_argument(
        "--section",
        action="append",
        default=[],
        help=(
            "Filtra preguntas por cabecera del archivo. Acepta nombre completo o parcial, "
            "por ejemplo: \"Examenes y convocatorias\", examenes, hibridas."
        ),
    )
    parser.add_argument(
        "--offset",
        type=int,
        default=0,
        help="Salta las primeras N preguntas despues de aplicar filtros.",
    )
    parser.add_argument("--persist-dir", default=str(DEFAULT_CHROMA_PERSIST_DIR))
    parser.add_argument("--collection", default=DEFAULT_CHROMA_COLLECTION)
    parser.add_argument("--manifest", default=str(DEFAULT_SEMANTIC_MANIFEST_PATH))
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--tabular-limit", type=int, default=25)
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--max-cases", type=int, default=None)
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
    parser.add_argument(
        "--include-final-llm",
        action="store_true",
        help="Genera tambien respuesta final con LLM sobre el contexto recuperado.",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=5,
        help="Muestra progreso cada N preguntas durante evaluaciones largas.",
    )
    return parser.parse_args()


def load_questions(
    questions_file: Path,
    inline_questions: list[str],
    max_cases: int | None,
    *,
    sections: list[str],
    offset: int,
) -> list[str]:
    # Lee preguntas desde archivo con secciones Markdown simples y/o --question.
    questions: list[str] = []
    wanted_sections = tuple(normalize_section_name(section) for section in sections if section.strip())
    current_section = normalize_section_name("default")
    if questions_file.exists():
        for raw_line in questions_file.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("#"):
                section_name = parse_section_header(line)
                if section_name:
                    current_section = normalize_section_name(section_name)
                continue
            if wanted_sections and not section_matches(current_section, wanted_sections):
                continue
            if line:
                questions.append(line)
    for question in inline_questions:
        text = question.strip()
        if text:
            questions.append(text)
    if offset > 0:
        questions = questions[offset:]
    if max_cases is not None:
        questions = questions[:max_cases]
    return questions


def parse_section_header(line: str) -> str | None:
    # Cabeceras tipo "# Examenes y convocatorias" permiten filtrar subconjuntos con --section.
    text = line.lstrip("#").strip()
    if not text:
        return None
    return text


def normalize_section_name(value: str) -> str:
    # Acepta nombres completos, parciales, con/sin acentos y algunos aliases legacy.
    lowered = value.strip().lstrip("#").strip().lower()
    lowered = "".join(
        char
        for char in unicodedata.normalize("NFD", lowered)
        if unicodedata.category(char) != "Mn"
    )
    lowered = re.sub(r"[^a-z0-9]+", " ", lowered)
    lowered = re.sub(r"\s+", " ", lowered).strip()
    aliases = {
        "tabular": "tabulares",
        "tabulares": "tabulares",
        "semantic": "semanticas",
        "semantica": "semanticas",
        "semanticas": "semanticas",
        "hybrid": "hibridas",
        "hibrida": "hibridas",
        "hibridas": "hibridas",
        "ambigua": "ambiguas",
        "ambiguas": "ambiguas",
    }
    return aliases.get(lowered, lowered)


def section_matches(current_section: str, wanted_sections: tuple[str, ...]) -> bool:
    # Permite --section "Examenes y convocatorias" y tambien --section examenes.
    return any(
        current_section == wanted
        or wanted in current_section
        or current_section in wanted
        for wanted in wanted_sections
        if wanted
    )


def evaluate_questions(
    *,
    questions: list[str],
    persist_dir: Path,
    collection: str,
    manifest_path: Path,
    top_k: int,
    tabular_limit: int,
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
    include_final_llm: bool,
    progress_every: int,
) -> list[EvaluationCase]:
    # Construye el motor agente una vez, despues procesa todas las preguntas.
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

    cases: list[EvaluationCase] = []
    total = len(questions)
    if total:
        print(
            f"[real_eval] Inicio: {total} preguntas, final_llm={'on' if include_final_llm else 'off'}, "
            f"modelo={llm_model}",
            flush=True,
        )
    for index, question in enumerate(questions, start=1):
        response = engine.answer(
            EngineRequest(
                question=question,
                use_llm=True,
                use_final_llm=include_final_llm,
                semantic_top_k=top_k,
                tabular_limit=tabular_limit,
                llm_max_context_chars=llm_max_context_chars,
            )
        )
        if progress_every > 0 and (index == 1 or index == total or index % progress_every == 0):
            final_state = "off"
            if include_final_llm:
                final_state = "fallback" if response.llm_final_used_fallback else "ok"
            print(
                f"[real_eval] {index}/{total} {f'real_{index:03d}'} "
                f"coverage={response.coverage.status} tools={','.join(step.step.tool for step in response.steps)} "
                f"final_llm={final_state}",
                flush=True,
            )
        cases.append(
            EvaluationCase(
                case_id=f"real_{index:03d}",
                question=question,
                answer=response.answer,
                deterministic_answer=response.deterministic_answer,
                retrieved_context=response.retrieved_context,
                llm_final_answer=response.llm_final_answer,
                llm_final_used_fallback=response.llm_final_used_fallback,
                llm_final_failure_reason=response.llm_final_failure_reason,
                answer_status=response.answer_status,
                complexity=response.plan.complexity,
                planner=response.plan.planner,
                tools=[step.step.tool for step in response.steps],
                coverage_status=response.coverage.status,
                coverage_explanation=response.coverage.explanation,
                sources_count=len(response.sources),
                used_fallback=response.used_fallback,
                failure_reason=response.failure_reason,
                warnings=list(response.warnings),
            )
        )
    return cases


def retrieve_question(
    *,
    retrieval: Any,
    question: str,
    manifest_path: Path,
    top_k: int,
    tabular_limit: int,
) -> None:
    # API legacy eliminada: real_eval usa AcademicQueryEngine.
    raise RuntimeError("retrieve_question fue retirado; usa AcademicQueryEngine.")


def write_outputs(output_root: Path, cases: list[EvaluationCase]) -> Path:
    # Produce JSONL para analisis automatico y Markdown para revision humana.
    run_dir = output_root / datetime.now().strftime("real_eval_%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)

    jsonl_path = run_dir / "real_eval_results.jsonl"
    markdown_path = run_dir / "real_eval_report.md"
    summary_path = run_dir / "real_eval_summary.json"

    with jsonl_path.open("w", encoding="utf-8", newline="\n") as handle:
        for case in cases:
            handle.write(json.dumps(asdict(case), ensure_ascii=False, sort_keys=True))
            handle.write("\n")

    markdown_path.write_text(build_markdown_report(cases), encoding="utf-8")
    summary_path.write_text(
        json.dumps(build_summary(cases), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return run_dir


def build_summary(cases: list[EvaluationCase]) -> dict[str, Any]:
    # Resumen minimo de planificacion, cobertura y fallbacks.
    return {
        "cases_total": len(cases),
        "planner_fallbacks": sum(1 for case in cases if case.used_fallback),
        "coverage": _count_values(case.coverage_status for case in cases),
        "complexities": _count_values(case.complexity for case in cases),
        "tools": _count_values(tool for case in cases for tool in case.tools),
        "answer_status": _count_values(case.answer_status for case in cases),
        "llm_final_fallbacks": sum(1 for case in cases if case.llm_final_used_fallback),
    }


def build_markdown_report(cases: list[EvaluationCase]) -> str:
    # Reporte legible para revisar respuestas una a una.
    lines = [
        "# Evaluacion de preguntas reales",
        "",
        "Esta salida muestra plan, herramientas, cobertura y respuesta del motor agente.",
        "",
    ]
    for case in cases:
        lines.extend(
            [
                f"## {case.case_id}",
                "",
                f"**Pregunta:** {case.question}",
                "",
                f"**Plan:** `{case.complexity}` con planner `{case.planner}`",
                "",
                f"**Cobertura:** `{case.coverage_status}` - {case.coverage_explanation}",
                "",
                f"**Fuentes:** {case.sources_count}",
                "",
                f"**Respuesta:** `{case.answer_status}`",
                "",
            ]
        )
        if case.tools:
            lines.append("**Herramientas:**")
            for tool in case.tools:
                lines.append(f"- {tool}")
            lines.append("")
        if case.used_fallback:
            lines.append("**Fallback de planner:** activado")
            lines.append("")
        if case.failure_reason:
            lines.append(f"**Motivo:** `{case.failure_reason}`")
            lines.append("")
        if case.warnings:
            lines.append("**Advertencias:**")
            for warning in case.warnings:
                lines.append(f"- {warning}")
            lines.append("")
        lines.extend(
            [
                "### Contexto Recuperado",
                "",
                "```text",
                case.retrieved_context.strip(),
                "```",
                "",
                "### Respuesta Sin LLM Final",
                "",
                "```text",
                case.deterministic_answer.strip(),
                "```",
                "",
                "### Respuesta Con LLM Final",
                "",
                "```text",
                case.answer.strip(),
                "```",
                "",
            ]
        )
        if case.llm_final_used_fallback:
            lines.extend(
                [
                    "**Fallback LLM final:** activado",
                    "",
                    f"**Motivo LLM final:** `{case.llm_final_failure_reason}`",
                    "",
                ]
            )
    return "\n".join(lines).strip() + "\n"


def _count_values(values: Any) -> dict[str, int]:
    # Counter pequeno sin depender de colecciones externas en la salida.
    counts: dict[str, int] = {}
    for value in values:
        key = str(value)
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


def main() -> None:
    args = parse_args()
    questions = load_questions(
        questions_file=Path(args.questions_file),
        inline_questions=args.question,
        max_cases=args.max_cases,
        sections=args.section,
        offset=args.offset,
    )
    if not questions:
        print(
            "No hay preguntas para evaluar. "
            "Usa --question o crea data/real_eval/questions.txt con una pregunta por linea."
        )
        return

    cases = evaluate_questions(
        questions=questions,
        persist_dir=Path(args.persist_dir),
        collection=args.collection,
        manifest_path=Path(args.manifest),
        top_k=args.top_k,
        tabular_limit=args.tabular_limit,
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
        include_final_llm=args.include_final_llm,
        progress_every=args.progress_every,
    )
    run_dir = write_outputs(Path(args.output_root), cases)
    print(
        json.dumps(
            {
                "run_dir": str(run_dir),
                "summary": build_summary(cases),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Protocol

from rag_app.academic_course_comparison import extract_academic_courses, looks_academic_course_comparison
from rag_app.query_engine.models import CoverageReport, QueryPlan, StepExecution
from rag_app.text_utils import normalize_text


class FinalTextClient(Protocol):
    def generate_text(self, prompt: str, *, system: str) -> str: ...


@dataclass(slots=True, frozen=True)
class FinalAnswerResult:
    text: str
    used_fallback: bool
    failure_reason: str | None = None
    provider: str | None = None
    model: str | None = None


FINAL_ANSWER_SYSTEM_PROMPT = """
Eres un asistente academico para la ETSI de la Universidad de Huelva.

Tu tarea es redactar una respuesta final usando solo el contexto recuperado.
No puedes inventar datos, fechas, aulas, horarios, porcentajes, asignaturas,
titulaciones, profesorado ni normativa. Si el contexto no basta, dilo de forma
explicita y concreta.

Reglas:
- Responde en espanol.
- No menciones herramientas, prompts, JSON, contexto recuperado, evidencia,
  bloques, fuentes internas ni detalles tecnicos del sistema.
- Empieza por la respuesta, sin introducciones largas.
- Si hay datos tabulares, respeta todas las filas relevantes.
- En examenes, conserva las fechas numericas exactamente como aparecen. No
  conviertas 16/1 en 16 de febrero ni infieras el mes desde el nombre de la
  convocatoria.
- El nombre de la convocatoria no determina necesariamente el mes real del
  examen.
- Si hay fragmentos de guia, sintetizalos sin copiar trozos rotos.
- Si la pregunta combina varias cosas, separa la respuesta por partes.
- Si la pregunta compara cursos academicos, organiza la respuesta por curso
  academico primero y despues cierra con diferencias, similitudes o cambios.
- En comparaciones por curso, no mezcles datos de anos distintos sin etiquetar
  el curso academico. Si un curso no tiene evidencia, indicalo.
- Si una parte falta, indica exactamente que parte falta.
- No uses conocimiento externo: solo la informacion incluida en el prompt.
""".strip()


class FinalAnswerGenerator:
    def __init__(
        self,
        *,
        client: FinalTextClient,
        provider: str = "ollama",
        model: str | None = None,
    ) -> None:
        self.client = client
        self.provider = provider
        self.model = model

    def generate(
        self,
        *,
        question: str,
        plan: QueryPlan,
        steps: tuple[StepExecution, ...],
        coverage: CoverageReport,
        deterministic_answer: str,
        max_context_chars: int,
    ) -> FinalAnswerResult:
        if coverage.status == "insufficient":
            return FinalAnswerResult(
                text=deterministic_answer,
                used_fallback=True,
                failure_reason="Cobertura insuficiente para llamar al LLM final.",
                provider=self.provider,
                model=self.model,
            )
        if coverage.status == "partial" and not _has_retrieved_payload(steps):
            return FinalAnswerResult(
                text=deterministic_answer,
                used_fallback=True,
                failure_reason="Cobertura parcial sin evidencia real para llamar al LLM final.",
                provider=self.provider,
                model=self.model,
            )
        retrieved_context = build_retrieved_context(
            question=question,
            plan=plan,
            steps=steps,
            coverage=coverage,
            max_chars=max_context_chars,
        )
        if not _has_retrieved_payload(steps):
            return FinalAnswerResult(
                text=deterministic_answer,
                used_fallback=True,
                failure_reason="No hay contexto recuperado suficiente para llamar al LLM final.",
                provider=self.provider,
                model=self.model,
            )
        prompt = _build_final_prompt(
            question=question,
            coverage=coverage,
            retrieved_context=retrieved_context,
            deterministic_answer=deterministic_answer,
        )
        try:
            answer = self.client.generate_text(prompt, system=FINAL_ANSWER_SYSTEM_PROMPT)
            answer = _sanitize_final_answer(answer)
            validation_error = _validate_final_answer(answer, coverage, question=question, steps=steps)
            if validation_error:
                raise RuntimeError(validation_error)
            return FinalAnswerResult(
                text=answer,
                used_fallback=False,
                provider=self.provider,
                model=self.model,
            )
        except Exception as exc:
            return FinalAnswerResult(
                text=deterministic_answer,
                used_fallback=True,
                failure_reason=str(exc),
                provider=self.provider,
                model=self.model,
            )


def build_retrieved_context(
    *,
    question: str,
    plan: QueryPlan,
    steps: tuple[StepExecution, ...],
    coverage: CoverageReport,
    max_chars: int = 12000,
) -> str:
    parts: list[str] = [
        f"Pregunta: {question}",
        f"Cobertura: {coverage.status} - {coverage.explanation}",
        f"Complejidad: {plan.complexity}",
        "Pasos ejecutados:",
    ]
    for item in steps:
        if item.step.tool == "verify_coverage":
            continue
        result = item.result
        parts.append(
            f"- {item.step.id}: tool={item.step.tool}, result_type={result.result_type}, "
            f"intent={result.intent}, status={result.status}, quality={result.quality}"
        )
        if result.entities:
            parts.append("  Entidades:")
            parts.append(_to_json(result.entities))
        if result.rows:
            parts.append("  Filas:")
            parts.append(_to_json(result.rows[:80]))
        if isinstance(result.data, dict):
            signals = result.data.get("signals")
            if signals:
                parts.append("  Senales:")
                parts.append(_to_json(signals))
            for key in ("degrees", "subjects", "counts", "schedules", "exams", "events", "sections", "professors", "guides"):
                value = result.data.get(key)
                if value:
                    parts.append(f"  Data.{key}:")
                    parts.append(_to_json(value))
        if result.evidence:
            parts.append("  Evidencia:")
            for evidence in result.evidence[:12]:
                parts.append(f"  - {evidence.title}")
                if evidence.rows:
                    parts.append(_to_json(evidence.rows[:40]))
                if evidence.text:
                    parts.append(_compact_text(evidence.text, max_len=1800))
    text = "\n".join(part for part in parts if part)
    if len(text) <= max_chars:
        return text
    return text[: max(0, max_chars - 80)].rstrip() + "\n...[contexto truncado por limite]..."


def _build_final_prompt(
    *,
    question: str,
    coverage: CoverageReport,
    retrieved_context: str,
    deterministic_answer: str,
) -> str:
    return f"""
Pregunta del usuario:
{question}

Estado de cobertura calculado:
{coverage.status} - {coverage.explanation}

Contexto recuperado de las bases de datos:
{retrieved_context}

Respuesta determinista disponible como fallback:
{deterministic_answer}

Redacta ahora la respuesta final para el usuario usando solo ese contexto.
Si hay comparacion por curso academico, separa los datos por curso antes de comparar y termina con un cierre de diferencias, similitudes o cambios segun pida la pregunta.
""".strip()


def _has_retrieved_payload(steps: tuple[StepExecution, ...]) -> bool:
    for item in steps:
        if item.step.tool == "verify_coverage":
            continue
        result = item.result
        if result.tool == "answer_static_app_info":
            return True
        if _only_missing_course_rows(result):
            continue
        if result.rows or result.contexts or result.evidence:
            return True
        if result.data and result.result_type not in {"entity_resolution", "multi_entity_resolution", "insufficient", "no_evidence"}:
            return True
    return False


def _only_missing_course_rows(result) -> bool:
    if result.result_type != "comparison" or not result.rows:
        return False
    saw_real_value = False
    for row in result.rows:
        values = row.get("valores")
        if not isinstance(values, list) or not values:
            return False
        for value in values:
            if "sin evidencia recuperada" not in normalize_text(str(value)):
                saw_real_value = True
    return not saw_real_value


def _sanitize_final_answer(answer: str) -> str:
    text = str(answer or "").strip()
    if not text:
        return ""
    text = re.sub(r"\s*\[(?:S|T|A)\d+\]", "", text)
    text = _strip_internal_reference_phrases(text)
    blocked_prefixes = (
        "contexto recuperado:",
        "datos recuperados:",
        "evidencia:",
        "herramientas:",
        "tool=",
    )
    lines = []
    for line in text.splitlines():
        stripped = line.strip()
        if any(normalize_text(stripped).startswith(prefix) for prefix in blocked_prefixes):
            continue
        lines.append(line.rstrip())
    return "\n".join(lines).strip()


def _strip_internal_reference_phrases(text: str) -> str:
    cleaned = text.strip()
    patterns = (
        r"^\s*bas[aá]ndome\s+en\s+el\s+contexto\s+(?:recuperado|proporcionado|disponible)\s*,?\s*(?:aqu[ií]\s+tienes\s+)?",
        r"^\s*bas[aá]ndome\s+en\s+la\s+(?:evidencia|informacion|información)\s+(?:recuperada|proporcionada|disponible)\s*,?\s*(?:aqu[ií]\s+tienes\s+)?",
        r"^\s*(?:segun|según|de acuerdo con|con)\s+el\s+contexto\s+(?:recuperado|proporcionado|disponible)\s*,?\s*",
        r"^\s*(?:segun|según|de acuerdo con|con)\s+la\s+(?:evidencia|informacion|información)\s+(?:recuperada|proporcionada|disponible)\s*,?\s*",
        r"^\s*el\s+contexto\s+(?:recuperado|proporcionado|disponible)\s+(?:indica|dice|muestra)\s+que\s+",
        r"^\s*la\s+(?:evidencia|informacion|información)\s+(?:recuperada|proporcionada|disponible)\s+(?:indica|dice|muestra)\s+que\s+",
    )
    changed = True
    while changed:
        changed = False
        for pattern in patterns:
            new_cleaned = re.sub(pattern, "", cleaned, flags=re.IGNORECASE)
            if new_cleaned != cleaned:
                cleaned = new_cleaned.lstrip()
                changed = True
    if cleaned:
        cleaned = cleaned[0].upper() + cleaned[1:]
    return cleaned


def _validate_final_answer(answer: str, coverage: CoverageReport, *, question: str = "", steps: tuple[StepExecution, ...] = ()) -> str | None:
    if not answer:
        return "El LLM final devolvio una respuesta vacia."
    normalized = normalize_text(answer)
    forbidden = (
        "contexto recuperado",
        "contexto proporcionado",
        "contexto disponible",
        "evidencia recuperada",
        "evidencia proporcionada",
        "bloques recuperados",
        "herramienta",
        "tool=",
        "json",
    )
    if any(term in normalized for term in forbidden):
        return "La respuesta del LLM final menciono detalles internos."
    if coverage.status == "insufficient":
        confident_markers = ("la fecha es", "el examen es", "se evalua con", "el plazo es")
        if any(marker in normalized for marker in confident_markers) and "no encuentro" not in normalized:
            return "La respuesta del LLM final afirma datos pese a cobertura insuficiente."
    requested_courses = _requested_courses(question, steps)
    if requested_courses and looks_academic_course_comparison(question):
        missing_mentions = [course for course in requested_courses if course not in answer]
        if missing_mentions and "sin evidencia" not in normalized and "no encuentro" not in normalized and "no hay" not in normalized:
            return "La respuesta del LLM final no separo o no menciono todos los cursos academicos solicitados."
    return None


def _requested_courses(question: str, steps: tuple[StepExecution, ...]) -> tuple[str, ...]:
    courses = list(extract_academic_courses(question))
    for item in steps:
        raw = item.result.data.get("requested_academic_courses") if isinstance(item.result.data, dict) else None
        if isinstance(raw, list):
            courses.extend(str(course) for course in raw)
    return tuple(dict.fromkeys(course for course in courses if course))


def _to_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, default=str)


def _compact_text(text: str, *, max_len: int) -> str:
    compacted = " ".join(str(text or "").split())
    if len(compacted) <= max_len:
        return compacted
    return compacted[: max(0, max_len - 20)].rstrip() + "..."

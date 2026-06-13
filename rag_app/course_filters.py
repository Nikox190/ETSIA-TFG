from __future__ import annotations

# Inferencia de curso academico para filtros semanticos y tabulares.
# Combina expresiones del usuario, fecha actual y manifiesto del corpus.
# query_filters.py usa estas funciones para Chroma, mientras tabular.py las usa
# para elegir curso_lote en MySQL y para fallback a cursos anteriores.

import json
import re
import unicodedata
from datetime import date
from pathlib import Path


ACADEMIC_COURSE_RE = re.compile(r"\b(20\d{2})\s*[-/]\s*((?:20)?\d{2})\b")
CURRENT_COURSE_MARKERS = ("este curso", "curso actual", "curso vigente", "este ano", "ano actual")
LATEST_COURSE_MARKERS = ("ultimo curso", "curso mas reciente")
PREVIOUS_COURSE_MARKERS = (
    "curso anterior",
    "curso pasado",
    "curso previo",
    "ano anterior",
    "ano pasado",
)
NEXT_COURSE_MARKERS = ("curso siguiente", "curso proximo")


def infer_course_filter(question: str, *, manifest_path: Path | None = None, today: date | None = None) -> str | None:
    # Si el usuario no concreta curso, se usa el curso academico vigente.
    requested = infer_requested_course_filter(question, manifest_path=manifest_path, today=today)
    if requested:
        return requested
    return current_academic_course(today=today)


def infer_requested_course_filter(
    question: str,
    *,
    manifest_path: Path | None = None,
    today: date | None = None,
) -> str | None:
    # Devuelve solo cursos pedidos o inferidos explicitamente, sin aplicar default.
    # Es importante para normativa/plazos, donde no siempre conviene forzar curso actual.
    explicit = extract_academic_course(question)
    if explicit:
        return explicit

    normalized = _normalize_for_markers(question)
    offset = extract_academic_course_offset(question)
    if offset is not None:
        return shift_academic_course(current_academic_course(today=today), offset)

    if any(marker in normalized for marker in CURRENT_COURSE_MARKERS):
        return current_academic_course(today=today)

    if any(marker in normalized for marker in LATEST_COURSE_MARKERS):
        latest = latest_course_from_manifest(manifest_path)
        if latest:
            return latest
    return None


def extract_academic_course(text: str) -> str | None:
    # Acepta 2025-2026, 2025/2026 e incluso final corto 2025-26.
    matches = list(ACADEMIC_COURSE_RE.finditer(text))
    if not matches:
        return None
    for match in reversed(matches):
        start_year = int(match.group(1))
        end_part = match.group(2)
        end_year = int(end_part) if len(end_part) == 4 else 2000 + int(end_part)
        if end_year == start_year + 1:
            return f"{start_year}-{end_year}"
    return None


def extract_academic_course_offset(question: str) -> int | None:
    # "curso anterior" y "curso siguiente" se resuelven contra el curso vigente.
    normalized = _normalize_for_markers(question)
    if any(marker in normalized for marker in PREVIOUS_COURSE_MARKERS):
        return -1
    if any(marker in normalized for marker in NEXT_COURSE_MARKERS):
        return 1
    return None


def current_academic_course(*, today: date | None = None) -> str:
    # En la ETSI el curso academico cambia en septiembre.
    today = today or date.today()
    start_year = today.year if today.month >= 9 else today.year - 1
    return f"{start_year}-{start_year + 1}"


def shift_academic_course(course: str, offset: int) -> str:
    # Permite mover etiquetas 2025-2026 a 2024-2025 o 2026-2027.
    normalized = extract_academic_course(course)
    if not normalized:
        return course
    start_year = int(normalized.split("-", 1)[0]) + offset
    return f"{start_year}-{start_year + 1}"


def latest_course_from_manifest(manifest_path: Path | None) -> str | None:
    # El manifiesto puede tener formato nuevo por fuentes o formato legacy por cursos.
    courses = available_academic_courses(manifest_path)
    if not courses:
        return None
    return courses[-1]


def available_academic_courses(manifest_path: Path | None) -> tuple[str, ...]:
    # Devuelve todos los cursos de guias cargados en el manifiesto, normalizados
    # como 2025-2026 y ordenados por ano de inicio.
    if manifest_path is None or not manifest_path.exists():
        return ()
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return ()
    courses: list[str] = []
    guide_items = list(manifest.get("courses", []))
    guide_items.extend((manifest.get("sources") or {}).get("guides") or [])
    for item in guide_items:
        if not isinstance(item, dict):
            continue
        value = str(item.get("curso_academico") or item.get("course") or "").strip()
        normalized = extract_academic_course(value)
        if normalized and normalized not in courses:
            courses.append(normalized)
    return tuple(sorted(courses, key=_academic_course_sort_key))


def _academic_course_sort_key(value: str) -> tuple[int, str]:
    try:
        return int(str(value).split("-", 1)[0]), str(value)
    except ValueError:
        return 9999, str(value)


def _normalize_for_markers(value: str) -> str:
    # Normalizacion propia para expresiones temporales con acentos.
    text = unicodedata.normalize("NFKD", value.lower())
    text = "".join(char for char in text if not unicodedata.combining(char))
    return re.sub(r"\s+", " ", text).strip()

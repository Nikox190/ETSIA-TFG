from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from database.connection import DatabaseError
from rag_app.config import DEFAULT_SEMANTIC_MANIFEST_PATH
from rag_app.entity_resolution.aliases import build_degree_aliases, build_subject_aliases, normalize_alias
from rag_app.entity_resolution.models import CatalogSubject
from tabular.queries import load_subject_candidates, load_titulacion_names


@dataclass(slots=True, frozen=True)
class CatalogIndex:
    degrees: tuple[str, ...]
    subjects: tuple[CatalogSubject, ...]

    @classmethod
    def from_sources(
        cls,
        *,
        academic_course: str | None = None,
        manifest_path: Path | None = DEFAULT_SEMANTIC_MANIFEST_PATH,
    ) -> "CatalogIndex":
        return _load_catalog(academic_course or "", str(manifest_path or ""))

    def degree_aliases(self) -> list[tuple[str, str]]:
        pairs: list[tuple[str, str]] = []
        seen: set[tuple[str, str]] = set()
        for degree in self.degrees:
            for alias in build_degree_aliases(degree):
                key = (alias, degree)
                if key not in seen:
                    seen.add(key)
                    pairs.append(key)
        return sorted(pairs, key=lambda item: len(item[0]), reverse=True)

    def subject_aliases(self, subject: CatalogSubject) -> set[str]:
        return build_subject_aliases(subject.nombre)

    def filtered_subjects(self, *, degree: str | None = None) -> tuple[CatalogSubject, ...]:
        if not degree:
            return self.subjects
        expected = _degree_key(degree)
        matches = tuple(item for item in self.subjects if _degree_keys_compatible(_degree_key(item.titulacion_nombre), expected))
        if not expected.startswith("doble grado"):
            simple_matches = tuple(item for item in matches if not _degree_key(item.titulacion_nombre).startswith("doble grado"))
            if simple_matches:
                return simple_matches
        return matches


@lru_cache(maxsize=32)
def _load_catalog(academic_course: str, manifest_path_text: str) -> CatalogIndex:
    manifest_path = Path(manifest_path_text) if manifest_path_text else None
    db_degrees: list[str] = []
    db_subjects: list[CatalogSubject] = []
    try:
        db_degrees.extend(str(item or "").strip() for item in load_titulacion_names())
    except DatabaseError:
        pass
    try:
        rows = load_subject_candidates(academic_course=academic_course or None, titulacion_nombre=None)
    except DatabaseError:
        rows = []
    for codigo, nombre, titulacion, course in rows:
        if codigo and nombre:
            db_subjects.append(
                CatalogSubject(
                    codigo=str(codigo).strip(),
                    nombre=str(nombre).strip(),
                    titulacion_nombre=str(titulacion or "").strip(),
                    curso_academico=str(course or "").strip() or None,
                    source="mysql",
                )
            )
    guide_subjects = _load_guide_subjects(manifest_path)
    degrees = _dedupe_strings([*db_degrees, *(item.titulacion_nombre for item in guide_subjects)])
    subjects = _dedupe_subjects([*db_subjects, *guide_subjects], academic_course=academic_course or None)
    return CatalogIndex(degrees=tuple(degrees), subjects=tuple(subjects))


def _load_guide_subjects(manifest_path: Path | None) -> list[CatalogSubject]:
    if manifest_path is None or not manifest_path.exists():
        return []
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    rows: list[CatalogSubject] = []
    course_items = list(manifest.get("courses", []))
    course_items.extend((manifest.get("sources") or {}).get("guides") or [])
    for course_info in course_items:
        if not isinstance(course_info, dict):
            continue
        default_course = str(course_info.get("curso_academico") or course_info.get("course") or "").strip()
        output_path = _resolve_manifest_output_path(manifest_path, course_info.get("output"))
        if not output_path or not output_path.exists():
            continue
        rows.extend(_iter_guide_subjects(output_path, default_course=default_course))
    return rows


def _resolve_manifest_output_path(manifest_path: Path, raw_output: object) -> Path | None:
    if not raw_output:
        return None
    output_path = Path(str(raw_output))
    if output_path.is_absolute():
        return output_path
    for candidate in (output_path, manifest_path.parent / output_path, manifest_path.parent.parent / output_path):
        if candidate.exists():
            return candidate
    return output_path


def _iter_guide_subjects(output_path: Path, *, default_course: str) -> list[CatalogSubject]:
    rows: list[CatalogSubject] = []
    try:
        with output_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                codigo = str(item.get("codigo_asignatura") or "").strip()
                nombre = str(item.get("nombre_asignatura") or "").strip()
                titulacion = str(item.get("titulacion_nombre") or "").strip()
                course = str(item.get("curso_academico") or default_course).strip()
                if codigo and nombre:
                    rows.append(
                        CatalogSubject(
                            codigo=codigo,
                            nombre=nombre,
                            titulacion_nombre=titulacion,
                            curso_academico=course or None,
                            source="manifest",
                        )
                    )
    except OSError:
        return []
    return rows


def _dedupe_strings(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        clean = str(value or "").strip()
        key = normalize_alias(clean)
        if clean and key not in seen:
            seen.add(key)
            result.append(clean)
    return result


def _dedupe_subjects(rows: list[CatalogSubject], *, academic_course: str | None) -> list[CatalogSubject]:
    seen: set[tuple[str, str, str, str]] = set()
    result: list[CatalogSubject] = []
    expected = (academic_course or "").replace("/", "-")
    for row in rows:
        if expected and (row.curso_academico or "").replace("/", "-") != expected:
            continue
        key = (
            row.codigo,
            normalize_alias(row.nombre),
            normalize_alias(row.titulacion_nombre),
            (row.curso_academico or "").replace("/", "-"),
        )
        if key in seen:
            continue
        seen.add(key)
        result.append(row)
    return result


def _degree_key(value: str) -> str:
    text = normalize_alias(value)
    text = __import__("re").sub(r"\([^)]*\)", " ", text)
    text = __import__("re").sub(r"\b20\d{2}\b", " ", text)
    return __import__("re").sub(r"\s+", " ", text).strip()


def _degree_keys_compatible(candidate: str, expected: str) -> bool:
    if candidate == expected:
        return True
    if expected.startswith("doble grado") and candidate.startswith("grado") and candidate in expected:
        return True
    if "ingenieria minera" in candidate and "explotacion de minas y recursos energeticos" in expected:
        return True
    if "explotacion de minas y recursos energeticos" in candidate and "ingenieria minera" in expected:
        return True
    return False

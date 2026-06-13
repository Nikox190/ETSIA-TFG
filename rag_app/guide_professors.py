from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from project_paths import PROJECT_ROOT
from rag_app.config import DEFAULT_SEMANTIC_MANIFEST_PATH
from rag_app.text_utils import normalize_text


@dataclass(slots=True, frozen=True)
class GuideContext:
    subject: str
    degree: str
    code: str
    academic_courses: tuple[str, ...]


@dataclass(slots=True, frozen=True)
class Professor:
    name: str
    email: str | None = None
    phone: str | None = None
    office: str | None = None
    coordinator: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "nombre": self.name,
            "email": self.email,
            "telefono": self.phone,
            "despacho": self.office,
            "coordinador": self.coordinator,
        }


@dataclass(slots=True, frozen=True)
class ProfessorGuideResult:
    course: str
    code: str
    subject: str
    degree: str
    source_url: str | None
    source_path: str
    professors: tuple[Professor, ...] = ()
    raw_block: str = ""
    additional_info: str = ""
    quality: str = "none"
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "curso_academico": self.course,
            "codigo_asignatura": self.code,
            "nombre_asignatura": self.subject,
            "titulacion_nombre": self.degree,
            "source_url": self.source_url,
            "source_path": self.source_path,
            "profesores": [item.to_dict() for item in self.professors],
            "raw_block": self.raw_block,
            "additional_info": self.additional_info,
            "quality": self.quality,
            "warnings": list(self.warnings),
        }


@dataclass(slots=True)
class _LoadedGuides:
    signature: tuple[tuple[str, float, int], ...]
    docs_by_course: dict[str, list[dict[str, Any]]] = field(default_factory=dict)


_GUIDE_CACHE: dict[Path, _LoadedGuides] = {}
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w.-]+\.\w+", flags=re.IGNORECASE)
_PHONE_RE = re.compile(r"\b(?:\+?34\s*)?(?:\d[\s.-]*){8,11}\b")
_COURSE_RE = re.compile(r"\b20\d{2}\s*[-/]\s*20\d{2}\b")


def extract_requested_courses(question: str) -> tuple[str, ...]:
    courses = []
    for match in _COURSE_RE.finditer(question):
        course = re.sub(r"\s*/\s*", "-", match.group(0))
        course = re.sub(r"\s*-\s*", "-", course)
        if course not in courses:
            courses.append(course)
    return tuple(courses)


def default_academic_course(manifest_path: Path = DEFAULT_SEMANTIC_MANIFEST_PATH) -> str | None:
    courses = _manifest_courses(manifest_path)
    return courses[-1] if courses else None


def find_professors_for_context(
    context: GuideContext,
    *,
    manifest_path: Path = DEFAULT_SEMANTIC_MANIFEST_PATH,
) -> list[ProfessorGuideResult]:
    loaded = _load_guides(manifest_path)
    results: list[ProfessorGuideResult] = []
    for course in context.academic_courses:
        docs = loaded.docs_by_course.get(course, [])
        doc = _find_guide_doc(docs, code=context.code, degree=context.degree)
        if doc is None:
            results.append(
                ProfessorGuideResult(
                    course=course,
                    code=context.code,
                    subject=context.subject,
                    degree=context.degree,
                    source_url=None,
                    source_path="",
                    quality="none",
                    warnings=("No se encontro una guia docente exacta para ese curso, codigo y titulacion.",),
                )
            )
            continue
        block = _professor_block(doc)
        professors, additional = _parse_professor_block(block)
        quality = "exact" if professors else "partial" if block else "none"
        warnings = ()
        if block and not professors:
            warnings = ("Se encontro el apartado de profesorado, pero no se pudo estructurar con seguridad.",)
        results.append(
            ProfessorGuideResult(
                course=str(doc.get("curso_academico") or course),
                code=str(doc.get("codigo_asignatura") or context.code),
                subject=str(doc.get("nombre_asignatura") or context.subject),
                degree=str(doc.get("titulacion_nombre") or context.degree),
                source_url=str(doc.get("source_url") or "") or None,
                source_path=str(doc.get("_source_path") or ""),
                professors=tuple(professors),
                raw_block=block,
                additional_info=additional,
                quality=quality,
                warnings=warnings,
            )
        )
    return results


def audit_professor_blocks(manifest_path: Path = DEFAULT_SEMANTIC_MANIFEST_PATH) -> dict[str, Any]:
    loaded = _load_guides(manifest_path)
    summary: dict[str, Any] = {"courses": {}, "total": 0, "with_block": 0, "structured": 0, "raw_only": 0, "missing": 0}
    for course, docs in sorted(loaded.docs_by_course.items()):
        course_summary = {"total": 0, "with_block": 0, "structured": 0, "raw_only": 0, "missing": 0}
        for doc in docs:
            course_summary["total"] += 1
            summary["total"] += 1
            block = _professor_block(doc)
            professors, _additional = _parse_professor_block(block)
            if not block:
                course_summary["missing"] += 1
                summary["missing"] += 1
            elif professors:
                course_summary["with_block"] += 1
                course_summary["structured"] += 1
                summary["with_block"] += 1
                summary["structured"] += 1
            else:
                course_summary["with_block"] += 1
                course_summary["raw_only"] += 1
                summary["with_block"] += 1
                summary["raw_only"] += 1
        summary["courses"][course] = course_summary
    return summary


def _load_guides(manifest_path: Path) -> _LoadedGuides:
    manifest_path = manifest_path.resolve()
    guide_files = _guide_files(manifest_path)
    signature = tuple((str(path), path.stat().st_mtime, path.stat().st_size) for _course, path in guide_files if path.exists())
    cached = _GUIDE_CACHE.get(manifest_path)
    if cached and cached.signature == signature:
        return cached
    docs_by_course: dict[str, list[dict[str, Any]]] = {}
    for course, path in guide_files:
        if not path.exists():
            continue
        docs = docs_by_course.setdefault(course, [])
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    doc = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(doc, dict):
                    doc["_source_path"] = str(path)
                    docs.append(doc)
    loaded = _LoadedGuides(signature=signature, docs_by_course=docs_by_course)
    _GUIDE_CACHE[manifest_path] = loaded
    return loaded


def _guide_files(manifest_path: Path) -> list[tuple[str, Path]]:
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    guides = data.get("sources", {}).get("guides", [])
    files: list[tuple[str, Path]] = []
    base = manifest_path.parent
    for item in guides if isinstance(guides, list) else []:
        if not isinstance(item, dict):
            continue
        course = str(item.get("curso_academico") or item.get("course") or "").strip()
        output = str(item.get("output") or "").strip()
        if not course or not output:
            continue
        path = Path(output)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
            if not path.exists():
                path = base / output
        files.append((course, path.resolve()))
    return files


def _manifest_courses(manifest_path: Path) -> tuple[str, ...]:
    courses = [course for course, path in _guide_files(manifest_path) if path.exists()]
    return tuple(sorted(dict.fromkeys(courses)))


def _find_guide_doc(docs: list[dict[str, Any]], *, code: str, degree: str) -> dict[str, Any] | None:
    code_key = normalize_text(code)
    degree_key = _degree_key(degree)
    exact = []
    code_matches = []
    for doc in docs:
        doc_code = normalize_text(str(doc.get("codigo_asignatura") or ""))
        if code_key and doc_code != code_key:
            continue
        code_matches.append(doc)
        if _degree_matches(str(doc.get("titulacion_nombre") or ""), degree_key):
            exact.append(doc)
    if exact:
        return exact[0]
    return code_matches[0] if len(code_matches) == 1 else None


def _professor_block(doc: dict[str, Any]) -> str:
    sections = doc.get("secciones")
    candidates: list[str] = []
    if isinstance(sections, dict):
        for key, value in sections.items():
            text = f"{key}\n{value}"
            if _has_professor_marker(text):
                candidates.append(_trim_professor_block(text))
    full_text = str(doc.get("texto_completo_limpio") or "")
    if _has_professor_marker(full_text):
        candidates.append(_trim_professor_block(full_text))
    candidates = [_clean_block(item) for item in candidates if _clean_block(item)]
    if not candidates:
        return ""
    candidates.sort(key=_professor_block_score, reverse=True)
    return candidates[0]


def _has_professor_marker(text: str) -> bool:
    normalized = normalize_text(text)
    return any(
        marker in normalized
        for marker in (
            "datos del profesorado",
            "profesores que imparten",
            "profesorado coordinador",
            "el profesorado de esta asignatura",
        )
    ) or ("nombre" in normalized and ("e mail" in normalized or "correo" in normalized) and "telefono" in normalized)


def _trim_professor_block(text: str) -> str:
    normalized = normalize_text(text)
    starts = [
        normalized.find(marker)
        for marker in (
            "datos del profesorado",
            "profesores que imparten",
            "el profesorado de esta asignatura",
        )
        if normalized.find(marker) >= 0
    ]
    start = min(starts) if starts else 0
    text = text[start:]
    stop_patterns = (
        r"\n\s*DATOS\s+ESPEC[IÍ]FICOS\b",
        r"\n\s*1\.\s*Descripci[oó]n\b",
        r"\n\s*2\.\s*Situaci[oó]n\b",
        r"\n\s*3\.\s*Objetivos\b",
        r"\n\s*4\.\s*Competencias\b",
        r"\n\s*5\.\s*Actividades\b",
        r"\n\s*6\.\s*Temario\b",
        r"\n\s*7\.\s*Bibliograf[ií]a\b",
        r"\n\s*8\.\s*Sistemas\b",
    )
    stops = [match.start() for pattern in stop_patterns for match in [re.search(pattern, text, flags=re.IGNORECASE)] if match]
    if stops:
        text = text[: min(stops)]
    return text


def _clean_block(text: str) -> str:
    lines = []
    for line in str(text or "").splitlines():
        clean = " ".join(line.split()).strip()
        if clean:
            lines.append(clean)
    return "\n".join(lines).strip()


def _professor_block_score(text: str) -> int:
    normalized = normalize_text(text)
    score = 0
    if "datos del profesorado" in normalized:
        score += 8
    if "nombre" in normalized and ("e mail" in normalized or "correo" in normalized):
        score += 5
    score += min(5, len(_EMAIL_RE.findall(text)))
    return score


def _parse_professor_block(block: str) -> tuple[list[Professor], str]:
    if not block:
        return [], ""
    lines = [line.strip() for line in block.splitlines() if line.strip()]
    professors: list[Professor] = []
    additional_lines: list[str] = []
    in_additional = False
    has_email_rows = any(_EMAIL_RE.search(line) for line in lines)
    for line in lines:
        normalized = normalize_text(line)
        if "datos adicionales" in normalized or "tutorias" in normalized and not _EMAIL_RE.search(line):
            in_additional = True
            additional_lines.append(line)
            continue
        if in_additional:
            additional_lines.append(line)
            continue
        if _is_professor_header(normalized):
            continue
        emails = _EMAIL_RE.findall(line)
        if emails:
            professor = _professor_from_email_line(line, emails[0])
            if professor and not _same_professor_seen(professors, professor):
                professors.append(professor)
            continue
        if has_email_rows:
            continue
        professor = _professor_from_name_line(line)
        if professor and not _same_professor_seen(professors, professor):
            professors.append(professor)
    return professors, "\n".join(additional_lines).strip()


def _professor_from_email_line(line: str, email: str) -> Professor | None:
    before, after = line.split(email, 1)
    coordinator = before.lstrip().startswith("*")
    name = before.lstrip("* ").strip(" -:;")
    name = re.sub(r"\b(?:Nombre|Profesor(?:a)?|Docente|Coordinador(?:a)?):\s*", "", name, flags=re.IGNORECASE).strip()
    name = re.sub(r"^(?:(?:nombre|correo|e-?mail|telefono|tel[eé]fono|despacho)\s+)+", "", name, flags=re.IGNORECASE).strip()
    if not name:
        return None
    phone_match = _PHONE_RE.search(after)
    phone = _normalize_phone(phone_match.group(0)) if phone_match else None
    return Professor(name=_clean_name(name), email=email, phone=phone, coordinator=coordinator)


def _professor_from_name_line(line: str) -> Professor | None:
    normalized = normalize_text(line)
    if _is_professor_header(normalized) or any(token in normalized for token in ("despacho", "horario", "tutorias", "telefono", "e mail", "correo")):
        return None
    if len(line) > 90 or len(line.split()) < 2:
        return None
    if re.search(r"\d", line):
        return None
    coordinator = line.lstrip().startswith("*")
    name = line.lstrip("* ").strip(" .:-;")
    if not _looks_like_person_name(name):
        return None
    return Professor(name=_clean_name(name), coordinator=coordinator)


def _is_professor_header(normalized: str) -> bool:
    return (
        not normalized
        or normalized in {"nombre e mail telefono", "nombre correo telefono", "datos del profesorado"}
        or normalized.startswith("datos del profesorado")
        or normalized.startswith("profesores que imparten")
        or normalized.startswith("curso cuatrimestre")
        or normalized.startswith("nombre:")
    )


def _looks_like_person_name(name: str) -> bool:
    words = [word for word in re.split(r"\s+", name.strip()) if word]
    if len(words) < 2 or len(words) > 7:
        return False
    lowered = normalize_text(name)
    if any(phrase in lowered for phrase in ("pendiente de concretar", "por contratar", "no indicado", "sin concretar")):
        return False
    blocked = {"datos", "curso", "cuatrimestre", "departamentos", "areas", "conocimiento", "asignatura"}
    return not any(word in blocked for word in lowered.split())


def _same_professor_seen(professors: list[Professor], professor: Professor) -> bool:
    key = (normalize_text(professor.name), normalize_text(professor.email or ""))
    for item in professors:
        if (normalize_text(item.name), normalize_text(item.email or "")) == key:
            return True
    return False


def _normalize_phone(phone: str) -> str:
    return " ".join(re.findall(r"\d+", phone))


def _clean_name(name: str) -> str:
    name = re.sub(r"\s+", " ", name).strip(" .:-;")
    return name


def _degree_key(value: str) -> str:
    text = normalize_text(value)
    text = re.sub(r"\([^)]*\)", " ", text)
    text = re.sub(r"\b20\d{2}\b", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _degree_matches(candidate: str, expected_key: str) -> bool:
    cand = _degree_key(candidate)
    exp = _degree_key(expected_key)
    return bool(cand and exp and (cand == exp or cand in exp or exp in cand))

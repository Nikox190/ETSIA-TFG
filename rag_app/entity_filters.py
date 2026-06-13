from __future__ import annotations

# Inferencia de entidades academicas mencionadas en preguntas: codigos,
# asignaturas y titulaciones, combinando MySQL y corpus semantico.
# Alimenta tanto query_filters.py (filtros Chroma) como tabular.py (filtros SQL),
# y usa MySQL + manifest semantico para resistir datos incompletos en una fuente.

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from database.connection import DatabaseError
from tabular.queries import load_subject_candidates, load_titulacion_names
from rag_app.text_utils import normalize_text, tokenize


SUBJECT_CODE_RE = re.compile(r"\b\d{6,10}\b")
ROMAN_VALUES = {
    "i": "1",
    "ii": "2",
    "iii": "3",
    "iv": "4",
    "v": "5",
}
NUMBER_TO_ROMAN = {value: key for key, value in ROMAN_VALUES.items()}
TITLE_PREFIXES = (
    "grado en ",
    "grado de ",
    "doble grado en ",
    "master universitario en ",
    "master en ",
    "máster universitario en ",
    "máster en ",
)


@dataclass(slots=True, frozen=True)
class EntityInference:
    # Resultado agregado para filtros semanticos: puede traer una entidad unica,
    # varias opciones candidatas o una titulacion detectada.
    codigo_asignatura: str | None = None
    codigos_asignatura: tuple[str, ...] = ()
    nombre_asignatura: str | None = None
    titulacion_nombre: str | None = None
    subject_candidates: tuple["SubjectCandidate", ...] = ()
    reasons: list[str] | None = None


@dataclass(slots=True, frozen=True)
class SubjectInference:
    # Resultado especifico de asignatura; codigos multiples indican ambiguedad
    # entre titulaciones o versiones de la misma asignatura.
    codigos: tuple[str, ...]
    nombre: str
    candidates: tuple["SubjectCandidate", ...] = ()


@dataclass(slots=True, frozen=True)
class SubjectCandidate:
    # Candidato proveniente de MySQL o del JSONL de guias docentes.
    codigo: str
    nombre: str
    titulacion_nombre: str
    curso_academico: str | None = None


def extract_subject_code(text: str) -> str | None:
    # Codigos numericos en la pregunta tienen maxima prioridad sobre aliases.
    match = SUBJECT_CODE_RE.search(text)
    return match.group(0) if match else None


def infer_semantic_entities(
    question: str,
    *,
    academic_course: str | None = None,
    manifest_path: Path | None = None,
) -> EntityInference:
    # Orquesta deteccion de codigo, titulacion y asignatura. La parte delicada
    # es no confundir palabras del nombre de asignatura con una titulacion.
    codigo = extract_subject_code(question)
    if not codigo:
        try:
            from rag_app.entity_resolution import resolve_entities as resolve_academic_entities

            resolved = resolve_academic_entities(question, academic_course=academic_course, manifest_path=manifest_path)
            selected = resolved.selected_candidates()
            candidates = tuple(
                SubjectCandidate(
                    codigo=item.codigo,
                    nombre=item.nombre,
                    titulacion_nombre=item.titulacion_nombre,
                    curso_academico=item.curso_academico,
                )
                for item in resolved.subject_candidates()
            )
            reasons: list[str] = []
            if resolved.degree:
                reasons.append("Se detecto una titulacion compatible con la pregunta.")
            if selected:
                reasons.append("Se resolvio una asignatura usando el resolver canonico span-first.")
            elif resolved.entity_status == "ambiguous":
                reasons.append("La mencion de asignatura es ambigua entre varias titulaciones.")
            elif resolved.entity_status == "unresolved":
                reasons.append("No se encontro una asignatura compatible con la mencion detectada.")
            return EntityInference(
                codigo_asignatura=selected[0].codigo if len(selected) == 1 else None,
                codigos_asignatura=tuple(item.codigo for item in selected),
                nombre_asignatura=selected[0].nombre if len(selected) == 1 else None,
                titulacion_nombre=resolved.degree,
                subject_candidates=candidates,
                reasons=reasons or None,
            )
        except Exception:
            pass
    titulacion = infer_titulacion_nombre(question, manifest_path=manifest_path)
    subject = None
    if not codigo:
        # Primero se resuelve la asignatura sin titulacion para detectar si
        # una palabra del nombre podria confundirse con una titulacion.
        subject_without_title = infer_subject_from_question(
            question,
            academic_course=academic_course,
            titulacion_nombre=None,
            manifest_path=manifest_path,
        )
        subject = infer_subject_from_question(
            question,
            academic_course=academic_course,
            titulacion_nombre=titulacion,
            manifest_path=manifest_path,
        ) if titulacion else subject_without_title
        if (
            titulacion
            and subject_without_title
            and _has_multiple_subject_titles(subject_without_title)
            and _title_signal_is_inside_subject_name(question, subject_without_title.nombre, titulacion)
        ):
            titulacion = None
            subject = subject_without_title
    reasons: list[str] = []
    if codigo:
        reasons.append("Se detecto un codigo de asignatura explicito en la pregunta.")
    elif subject and len(subject.codigos) == 1:
        reasons.append("Se resolvio una asignatura semantica compatible con la pregunta.")
    elif subject:
        reasons.append("Se resolvieron varias asignaturas semanticas con el mismo nombre.")
    if titulacion:
        reasons.append("Se detecto una titulacion compatible con la pregunta.")
    return EntityInference(
        codigo_asignatura=codigo or (subject.codigos[0] if subject and len(subject.codigos) == 1 else None),
        codigos_asignatura=(codigo,) if codigo else (subject.codigos if subject else ()),
        nombre_asignatura=subject.nombre if subject else None,
        titulacion_nombre=titulacion,
        subject_candidates=subject.candidates if subject else (),
        reasons=reasons or None,
    )


def _has_multiple_subject_titles(subject: SubjectInference) -> bool:
    # Indica si el mismo nombre/codigo aparece asociado a mas de una titulacion.
    titles = {normalize_text(candidate.titulacion_nombre) for candidate in subject.candidates if candidate.titulacion_nombre}
    return len(titles) > 1


def _title_signal_is_inside_subject_name(question: str, subject_name: str, titulacion_nombre: str) -> bool:
    # Evita falsos positivos: por ejemplo, una palabra de la titulacion puede
    # estar dentro del nombre de una asignatura y no ser un filtro real.
    question_norm = _normalize_subject_alias(question)
    subject_norm = _normalize_subject_alias(subject_name)
    if not subject_norm or subject_norm not in question_norm:
        return False
    remaining_question = question_norm.replace(subject_norm, " ")
    aliases = {
        _normalize_subject_alias(alias)
        for alias in build_titulacion_aliases(titulacion_nombre)
        if len(_subject_tokens(alias)) >= 1
    }
    aliases.discard("")
    if any(_contains_alias_phrase(remaining_question, alias) for alias in aliases):
        return False
    return any(_contains_alias_phrase(subject_norm, alias) for alias in aliases)


def infer_titulacion_nombre(question: str, *, manifest_path: Path | None = None) -> str | None:
    # Busca titulacion por alias completo, solape de tokens y reglas de dominio
    # para abreviaturas comunes como "ing informatica".
    normalized_question = normalize_text(question)
    question_tokens = set(tokenize(question))
    candidates = _load_titulacion_candidates(manifest_path=manifest_path)

    matches: list[tuple[int, int, str]] = []
    for alias, canonical in candidates:
        alias_tokens = set(tokenize(alias))
        if not alias_tokens:
            continue
        if alias in normalized_question:
            matches.append((3, len(alias), canonical))
            continue
        overlap = len(alias_tokens & question_tokens)
        if overlap >= max(2, len(alias_tokens)):
            matches.append((2, overlap, canonical))
            continue
        if len(alias_tokens) >= 2 and overlap == len(alias_tokens):
            matches.append((1, overlap, canonical))

    if not matches:
        return _infer_domain_titulacion_alias(normalized_question, candidates)

    matches.sort(key=lambda item: (item[0], item[1], len(item[2])), reverse=True)
    best_rank = matches[0][:2]
    best = [canonical for rank, size, canonical in matches if (rank, size) == best_rank]
    unique = sorted(set(best))
    if len(unique) == 1:
        return unique[0]
    return _resolve_titulacion_tie(unique, normalized_question)


def infer_subject_from_question(
    question: str,
    *,
    academic_course: str | None = None,
    titulacion_nombre: str | None = None,
    manifest_path: Path | None = None,
) -> SubjectInference | None:
    # Extrae una posible frase de asignatura y la puntua contra candidatos de
    # MySQL + guias. Se exige score alto para no filtrar Chroma con ruido.
    normalized_question = _normalize_subject_alias(question)
    phrase = _extract_subject_phrase(question, titulacion_nombre=titulacion_nombre)
    query_norm = _normalize_subject_alias(phrase)
    if not query_norm and not normalized_question:
        return None
    candidates = _load_subject_candidates(
        academic_course=academic_course,
        titulacion_nombre=titulacion_nombre,
        manifest_path=manifest_path,
    )
    scored: list[tuple[int, SubjectCandidate]] = []
    for candidate in candidates:
        score = max(
            _score_subject_match(query_norm, candidate.nombre),
            _score_subject_match_from_full_question(normalized_question, candidate.nombre),
        )
        if score:
            scored.append((score, candidate))
    if not scored:
        return None
    scored.sort(key=lambda item: (item[0], -len(item[1].nombre)), reverse=True)
    best_score = scored[0][0]
    if best_score < 70:
        return None
    best = [candidate for score, candidate in scored if score == best_score]
    unique_names = sorted({normalize_text(candidate.nombre) for candidate in best})
    if len(unique_names) > 1 and best_score < 95:
        return None
    candidates_by_key = {
        (
            candidate.codigo,
            normalize_text(candidate.nombre),
            normalize_text(candidate.titulacion_nombre),
            candidate.curso_academico or "",
        ): candidate
        for candidate in best
    }
    resolved_candidates = tuple(
        sorted(
            candidates_by_key.values(),
            key=lambda item: (normalize_text(item.titulacion_nombre), item.codigo),
        )
    )
    codes = tuple(sorted({candidate.codigo for candidate in resolved_candidates}))
    if not codes:
        return None
    return SubjectInference(codigos=codes, nombre=best[0].nombre, candidates=resolved_candidates)


def build_titulacion_aliases(canonical_name: str) -> set[str]:
    # Genera alias de usuario a partir del nombre oficial: sin prefijo, con ing,
    # variantes y/e, y sin parentesis.
    normalized = normalize_text(canonical_name).strip()
    aliases = {normalized}

    no_parens = re.sub(r"\s*\([^)]*\)", "", normalized).strip()
    aliases.add(no_parens)

    for value in list(aliases):
        for prefix in TITLE_PREFIXES:
            if value.startswith(prefix):
                stripped = value[len(prefix):].strip()
                if stripped:
                    aliases.add(stripped)
                    aliases.add(stripped.replace(" e ", " y "))
                    aliases.add(stripped.replace(" y ", " e "))
                    aliases.add(stripped.replace("ingenieria", "ing"))
        if value.startswith("grado "):
            stripped = value[len("grado "):].strip()
            if stripped:
                aliases.add(stripped)
                aliases.add(stripped.replace("ingenieria", "ing"))
                aliases.add(stripped.replace("ingenieria", "ingeniería"))
        if value.startswith("master "):
            stripped = value[len("master "):].strip()
            if stripped:
                aliases.add(stripped)
        if "explotacion de minas y recursos energeticos" in value:
            aliases.update(
                {
                    "explotacion de minas",
                    "minas y recursos energeticos",
                    "ingenieria en explotacion de minas y recursos energeticos",
                    "grado de ingenieria en explotacion de minas y recursos energeticos",
                }
            )

    return {alias for alias in aliases if alias}


def _load_titulacion_candidates(*, manifest_path: Path | None = None) -> list[tuple[str, str]]:
    # Carga titulaciones desde MySQL y completa con el corpus semantico para que
    # la inferencia siga funcionando si una de las fuentes no esta disponible.
    canonical_names: list[str] = []
    try:
        canonical_names.extend(load_titulacion_names())
    except DatabaseError:
        pass
    # Si MySQL no esta disponible o no contiene todo, se complementa con el
    # manifiesto/corpus semantico.
    canonical_names.extend(
        candidate.titulacion_nombre
        for candidate in _load_guide_subject_candidates(
            manifest_path,
            academic_course=None,
            titulacion_nombre=None,
        )
    )

    candidates: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for canonical_name in canonical_names:
        canonical = str(canonical_name or "").strip()
        if not canonical:
            continue
        for alias in build_titulacion_aliases(canonical):
            key = (alias, canonical)
            if key in seen:
                continue
            seen.add(key)
            candidates.append(key)
    return candidates


def _infer_domain_titulacion_alias(normalized_question: str, candidates: list[tuple[str, str]]) -> str | None:
    # Reglas manuales para expresiones frecuentes que no coinciden bien por tokens.
    available = {canonical: canonical for _, canonical in candidates}
    if (
        "doble grado" in normalized_question
        and "mecanica" in normalized_question
        and ("minas" in normalized_question or "minera" in normalized_question)
    ):
        for canonical in available:
            normalized = normalize_text(canonical)
            if (
                normalized.startswith("doble grado")
                and "mecanica" in normalized
                and ("minas" in normalized or "minera" in normalized)
            ):
                return canonical
    alias_targets = [
        (r"\bing\.?\s+informatica\b|\bing\s+informatica\b", "Grado en Ingeniería Informática"),
        (r"\bing\.?\s+mecanica\b|\bing\s+mecanica\b|\b(en|de)\s+mecanica\b", "Grado en Ingeniería Mecánica"),
        (r"\bing\.?\s+minera\b|\bing\s+minera\b|\b(en|de)\s+minas\b", "Grado en Ingeniería Minera"),
        (r"\bing\.?\s+electrica\b|\bing\s+electrica\b", "Grado en Ingeniería Eléctrica"),
        (r"\bing\.?\s+quimica\b|\bing\s+quimica\b", "Grado en Ingeniería Química Industrial"),
        (r"\bing\.?\s+agricola\b|\bing\s+agricola\b", "Grado en Ingeniería Agrícola"),
        (r"\bing\.?\s+forestal\b|\bing\s+forestal\b", "Grado en Ingeniería Forestal y del Medio Natural"),
        (r"\bexplotacion\s+de\s+minas\b|\bminas\s+y\s+recursos\s+energeticos\b", "Grado de Ingeniería en Explotación de Minas y Recursos Energéticos"),
    ]
    for pattern, canonical in alias_targets:
        if re.search(pattern, normalized_question) and canonical in available:
            return canonical
    if re.search(r"\bgrado\b.*\binformatica\b|\binformatica\b.*\bgrado\b", normalized_question):
        canonical = "Grado en Ingeniería Informática"
        if canonical in available:
            return canonical
    return None


def _resolve_titulacion_tie(candidates: list[str], normalized_question: str) -> str | None:
    # Si varias titulaciones empatan, usa pistas de tipo (master/doble grado/grado).
    normalized_candidates = [(candidate, normalize_text(candidate)) for candidate in candidates]
    if "master" in normalized_question:
        masters = [candidate for candidate, normalized in normalized_candidates if normalized.startswith("master ")]
        if len(masters) == 1:
            return masters[0]
    if "doble grado" in normalized_question:
        doubles = [candidate for candidate, normalized in normalized_candidates if normalized.startswith("doble grado ")]
        if len(doubles) == 1:
            return doubles[0]
    grados = [candidate for candidate, normalized in normalized_candidates if normalized.startswith(("grado en ", "grado de "))]
    if len(grados) == 1:
        return grados[0]
    return None


def _load_subject_candidates(
    *,
    academic_course: str | None,
    titulacion_nombre: str | None,
    manifest_path: Path | None = None,
) -> list[SubjectCandidate]:
    # Une candidatos estructurados y semanticos antes de deduplicar.
    return _dedupe_subject_candidates(
        [
            *_load_db_subject_candidates(
                academic_course=academic_course,
                titulacion_nombre=titulacion_nombre,
            ),
            *_load_guide_subject_candidates(
                manifest_path,
                academic_course=academic_course,
                titulacion_nombre=titulacion_nombre,
            ),
        ]
    )


def _load_db_subject_candidates(
    *,
    academic_course: str | None,
    titulacion_nombre: str | None,
) -> list[SubjectCandidate]:
    # Fuente preferente para asignaturas cargadas en MySQL tabular.
    try:
        rows = load_subject_candidates(
            academic_course=academic_course,
            titulacion_nombre=titulacion_nombre,
        )
    except DatabaseError:
        return []
    return [
        SubjectCandidate(
            codigo=str(codigo or "").strip(),
            nombre=str(nombre or "").strip(),
            titulacion_nombre=str(titulacion or "").strip(),
            curso_academico=str(curso or "").strip() or None,
        )
        for codigo, nombre, titulacion, curso in rows
        if codigo and nombre
    ]


def _dedupe_subject_candidates(rows: list[SubjectCandidate]) -> list[SubjectCandidate]:
    # Deduplicacion por codigo, nombre normalizado, titulacion y curso.
    candidates: list[SubjectCandidate] = []
    seen: set[tuple[str, str, str, str]] = set()
    for row in rows:
        codigo = str(row.codigo or "").strip()
        nombre = str(row.nombre or "").strip()
        titulacion = str(row.titulacion_nombre or "").strip()
        curso = str(row.curso_academico or "").strip()
        if not codigo or not nombre:
            continue
        key = (codigo, normalize_text(nombre), normalize_text(titulacion), curso)
        if key in seen:
            continue
        seen.add(key)
        candidates.append(
            SubjectCandidate(
                codigo=codigo,
                nombre=nombre,
                titulacion_nombre=titulacion,
                curso_academico=curso or None,
            )
        )
    return candidates


def _load_guide_subject_candidates(
    manifest_path: Path | None,
    *,
    academic_course: str | None,
    titulacion_nombre: str | None,
) -> list[SubjectCandidate]:
    # Fuente complementaria: lee asignaturas desde los JSONL declarados en manifest.json.
    rows = _load_all_guide_subject_candidates(manifest_path)
    if not rows:
        return []
    expected_course = academic_course.replace("/", "-") if academic_course else None
    expected_title = normalize_text(titulacion_nombre or "") if titulacion_nombre else None

    filtered: list[SubjectCandidate] = []
    seen: set[tuple[str, str, str]] = set()
    for course, codigo, nombre, titulacion in rows:
        if expected_course and course.replace("/", "-") != expected_course:
            continue
        if expected_title and normalize_text(titulacion) != expected_title:
            continue
        key = (codigo, normalize_text(nombre), normalize_text(titulacion))
        if key in seen:
            continue
        seen.add(key)
        filtered.append(
            SubjectCandidate(
                codigo=codigo,
                nombre=nombre,
                titulacion_nombre=titulacion,
                curso_academico=course,
            )
        )
    return filtered


@lru_cache(maxsize=16)
def _load_all_guide_subject_candidates(manifest_path: Path | None) -> tuple[tuple[str, str, str, str], ...]:
    # Cachea el catalogo semantico porque se consulta en cada pregunta.
    if manifest_path is None or not manifest_path.exists():
        return ()
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return ()

    rows: list[tuple[str, str, str, str]] = []
    course_items = list(manifest.get("courses", []))
    course_items.extend((manifest.get("sources") or {}).get("guides") or [])
    for course_info in course_items:
        if not isinstance(course_info, dict):
            continue
        course = str(course_info.get("curso_academico") or course_info.get("course") or "").strip()
        output_path = _resolve_manifest_output_path(manifest_path, course_info.get("output"))
        if not course or output_path is None or not output_path.exists():
            continue
        rows.extend(_iter_guide_subject_rows(output_path, default_course=course))
    return tuple(rows)


def _resolve_manifest_output_path(manifest_path: Path, raw_output: object) -> Path | None:
    # Soporta manifest con rutas absolutas, relativas al cwd o relativas al directorio del manifest.
    if not raw_output:
        return None
    output_path = Path(str(raw_output))
    if output_path.is_absolute():
        return output_path
    candidates = (
        output_path,
        manifest_path.parent / output_path,
        manifest_path.parent.parent / output_path,
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return output_path


def _iter_guide_subject_rows(output_path: Path, *, default_course: str) -> list[tuple[str, str, str, str]]:
    # Extrae solo metadatos de asignatura, no contenido textual de guia.
    rows: list[tuple[str, str, str, str]] = []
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
                    rows.append((course, codigo, nombre, titulacion))
    except OSError:
        return []
    return rows


def _extract_subject_phrase(question: str, *, titulacion_nombre: str | None) -> str:
    # Limpia la pregunta para quedarse con la parte que probablemente sea nombre
    # de asignatura, retirando intenciones y titulacion si ya se detecto.
    phrase = normalize_text(question)
    leading_patterns = (
        r"^que peso tienen las practicas en\s+",
        r"^que peso tienen las practicas de\s+",
        r"^que porcentaje tienen las practicas en\s+",
        r"^que porcentaje tienen las practicas de\s+",
        r"^cuanto valen las practicas en\s+",
        r"^cuanto valen las practicas de\s+",
        r"^como se evalua\s+",
        r"^como evalua\s+",
        r"^que criterios de evaluacion tiene\s+",
        r"^que sistemas de evaluacion tiene\s+",
        r"^que competencias especificas aparecen en\s+",
        r"^que competencias aparecen en\s+",
        r"^resume el temario de\s+",
        r"^que bibliografia recomienda\s+",
        r"^que recomienda la guia de\s+",
        r"^que dice la guia de\s+",
        r"^dime algo de\s+",
        r"^informacion sobre\s+",
    )
    for pattern in leading_patterns:
        phrase = re.sub(pattern, "", phrase).strip()
    if titulacion_nombre:
        titulacion_norm = normalize_text(titulacion_nombre)
        phrase = phrase.replace(titulacion_norm, " ").strip()
        for prefix in TITLE_PREFIXES:
            if titulacion_norm.startswith(prefix):
                stripped = titulacion_norm[len(prefix):].strip()
                phrase = phrase.replace(stripped, " ").strip()
                phrase = phrase.replace(stripped.replace("ingenieria", "ing"), " ").strip()
    phrase = re.sub(r"\b(en|del|de la|de|sobre)\s+(grado|doble grado|master).*$", "", phrase).strip()
    phrase = re.sub(
        r"\b(en|de|del|sobre)\s+(ing\.?\s+)?"
        r"(informatica|mecanica|minas|minera|electrica|quimica|agricola|forestal)\b.*$",
        "",
        phrase,
    ).strip()
    phrase = re.sub(r"\b(este curso|curso actual|curso academico|base actual|guia docente|guia)\b", " ", phrase)
    phrase = re.sub(r"\b(en|de|del|sobre)\b\s*$", "", phrase).strip()
    phrase = re.sub(r"\s+", " ", phrase).strip(" ?.!,:;")
    return phrase


def _subject_tokens(value: str) -> list[str]:
    normalized = normalize_text(value)
    tokens = re.findall(r"[a-z0-9]+", normalized)
    stopwords = {
        "de",
        "del",
        "la",
        "las",
        "el",
        "los",
        "y",
        "e",
        "en",
        "para",
        "sobre",
        "que",
        "dice",
        "guia",
        "docente",
    }
    return [token for token in tokens if token not in stopwords]


def _normalize_subject_alias(value: str) -> str:
    text = normalize_text(value)
    text = re.sub(r"\bbdd\b", "bases de datos", text)
    text = re.sub(r"\bmates\b", "matematicas", text)
    text = re.sub(r"\bmate\b", "matematicas", text)
    text = re.sub(r"\bfunda\b", "fundamentos", text)
    text = re.sub(r"\s+", " ", text).strip(" ?.!,:;")
    return text


def _subject_aliases_for_name(name: str) -> set[str]:
    # Alias de asignaturas frecuentes: romanos/numeros y abreviaturas como BDD.
    base = _normalize_subject_alias(name)
    aliases = {base}
    tokens = _subject_tokens(base)
    if not tokens:
        return aliases
    if tokens[-1] in ROMAN_VALUES:
        aliases.add(" ".join([*tokens[:-1], ROMAN_VALUES[tokens[-1]]]))
    if tokens[-1] in NUMBER_TO_ROMAN:
        aliases.add(" ".join([*tokens[:-1], NUMBER_TO_ROMAN[tokens[-1]]]))
    if base.startswith("matematicas "):
        aliases.add(base.replace("matematicas", "mates", 1))
        aliases.add(base.replace("matematicas", "matematica", 1))
    if base == "fundamentos de informatica":
        aliases.update({"funda de informatica", "funda informatica", "fundamentos informatica"})
    if base == "bases de datos":
        aliases.add("bdd")
    if base == "inteligencia artificial":
        aliases.add("ia")
    if base == "fundamentos geologicos de la ingenieria":
        aliases.update({"geologia", "fundamentos geologicos", "fundamentos de geologia"})
    return {_normalize_subject_alias(alias) for alias in aliases if alias}


def _subject_suffix_number(tokens: list[str]) -> str | None:
    if not tokens:
        return None
    last = tokens[-1]
    if last in ROMAN_VALUES:
        return ROMAN_VALUES[last]
    if last in NUMBER_TO_ROMAN:
        return last
    return None


def _score_subject_match(query: str, candidate_name: str) -> int:
    # Puntuacion conservadora: coincidencias exactas/alias altas, solapes parciales
    # solo si no contradicen sufijos tipo I/II.
    query_norm = _normalize_subject_alias(query)
    query_tokens = _subject_tokens(query_norm)
    if not query_tokens:
        return 0
    query_suffix = _subject_suffix_number(query_tokens)
    aliases = _subject_aliases_for_name(candidate_name)
    for alias in aliases:
        alias_tokens = _subject_tokens(alias)
        alias_suffix = _subject_suffix_number(alias_tokens)
        if query_suffix and alias_suffix and query_suffix != alias_suffix:
            continue
        if query_norm == alias:
            return 100
        if " ".join(query_tokens) == " ".join(alias_tokens):
            return 98
    best = 0
    query_token_set = set(query_tokens)
    for alias in aliases:
        alias_tokens = _subject_tokens(alias)
        alias_suffix = _subject_suffix_number(alias_tokens)
        if query_suffix and alias_suffix != query_suffix:
            continue
        alias_token_set = set(alias_tokens)
        overlap = len(query_token_set & alias_token_set)
        if overlap == len(query_token_set):
            best = max(best, 80 + overlap)
        elif overlap >= max(1, len(query_token_set) - 1) and len(query_token_set) >= 2:
            best = max(best, 50 + overlap)
    return best


def _score_subject_match_from_full_question(normalized_question: str, candidate_name: str) -> int:
    if not normalized_question:
        return 0
    best = 0
    query_tokens = _subject_tokens(normalized_question)
    query_suffix = _subject_suffix_number(query_tokens)
    for alias in _subject_aliases_for_name(candidate_name):
        if not alias:
            continue
        alias_tokens = _subject_tokens(alias)
        alias_suffix = _subject_suffix_number(alias_tokens)
        if query_suffix and alias_suffix != query_suffix:
            continue
        if _contains_alias_phrase(normalized_question, alias):
            best = max(best, 120)
            continue
        if not alias_tokens:
            continue
        if len(alias_tokens) >= 2 and all(token in normalized_question for token in alias_tokens):
            best = max(best, 75 + len(alias_tokens))
    return best


def _contains_alias_phrase(haystack: str, alias: str) -> bool:
    pattern = rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])"
    return re.search(pattern, haystack) is not None

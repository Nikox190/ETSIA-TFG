from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

from rag_app.academic_course_comparison import looks_academic_course_comparison
from rag_app.query_engine.models import CoverageReport, Evidence, QueryPlan, StepExecution, ToolResult
from rag_app.text_utils import normalize_text


class AnswerSynthesizer:
    def synthesize(
        self,
        *,
        question: str,
        plan: QueryPlan,
        steps: tuple[StepExecution, ...],
        coverage: CoverageReport,
    ) -> str:
        results = [item.result for item in steps if item.step.tool != "verify_coverage"]
        direct_answer = _first_direct_answer(results)
        if direct_answer:
            return direct_answer

        clarification = _first_result(results, "clarification")
        if clarification:
            return _render_clarification(clarification)

        schedules = _typed_rows(results, "schedule", "schedules")
        exams = _typed_rows(results, "exam", "exams")
        degrees = _typed_rows(results, "titulacion_list", "degrees")
        calendar_events = _typed_rows(results, "calendar_event", "events")
        calendar_counts = _typed_rows(results, "calendar_count", "counts")
        subject_counts = _typed_rows(results, "subject_count", "counts")
        professor_results = [item for item in results if item.result_type == "professor_list"]
        guide_results = [item for item in results if item.result_type == "guide_section" and item.contexts]
        subjects = _typed_rows(results, "subject_list", "subjects")
        aggregate = _first_result(results, "aggregate")
        comparison = _first_result(results, "comparison")
        ranked = _first_result(results, "ranked_list")
        academic_context = _first_result(results, "academic_context")

        sections: list[str] = []
        if academic_context:
            sections.append(_render_academic_context(academic_context))
        if degrees:
            sections.append(_render_degrees(degrees))
        if subject_counts:
            sections.append(_render_subject_count(subject_counts))
        if calendar_counts:
            sections.append(_render_calendar_count(calendar_counts))
        if calendar_events:
            sections.append(_render_calendar_events(calendar_events))
        if schedules:
            sections.append(_render_schedules(schedules, question=question))
        if exams:
            sections.append(_render_exams(exams, question=question))
        if professor_results:
            rendered = _render_professor_results(professor_results, question=question)
            if rendered:
                sections.append(rendered)
        if guide_results:
            rendered = _render_guides(guide_results, question=question)
            if rendered:
                sections.append(rendered)
        if comparison and comparison.rows:
            sections.append(_render_comparison(comparison.rows))
        if aggregate and aggregate.rows:
            sections.append(_render_rows("Resultado agregado", aggregate.rows))
        if ranked and ranked.rows:
            sections.append(_render_ranked(ranked.rows))
        if subjects and not sections:
            sections.append(_render_subjects(subjects))

        if sections:
            if coverage.status != "complete":
                note = _user_facing_partial_note(question, results)
                if note:
                    sections.append(note)
            return _sanitize_user_visible_answer("\n\n".join(section for section in sections if section).strip())

        return _sanitize_user_visible_answer(_empty_answer(question, coverage, results))


def _first_direct_answer(results: list[ToolResult]) -> str | None:
    for result in results:
        if result.tool in {"answer_static_app_info", "answer_unsupported_comparison"}:
            text = str(result.data.get("answer") or "")
            if text:
                return text.strip()
            for item in result.evidence:
                if item.kind == "system" and item.text:
                    return item.text.strip()
    return None


def _first_result(results: list[ToolResult], result_type: str) -> ToolResult | None:
    for result in results:
        if result.result_type == result_type:
            return result
    return None


def _typed_rows(results: list[ToolResult], result_type: str, data_key: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for result in results:
        if result.result_type != result_type:
            continue
        data_rows = result.data.get(data_key) if isinstance(result.data, dict) else None
        if isinstance(data_rows, dict):
            rows.append(dict(data_rows))
        elif isinstance(data_rows, list):
            rows.extend(dict(item) for item in data_rows if isinstance(item, dict))
        else:
            rows.extend(result.rows)
    return _unique_rows(rows)


def _unique_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    unique: list[dict[str, Any]] = []
    seen: set[tuple[tuple[str, str], ...]] = set()
    for row in rows:
        key = tuple(sorted((str(k), str(v)) for k, v in row.items() if v not in (None, "")))
        if key in seen:
            continue
        seen.add(key)
        unique.append(row)
    return unique


def _render_clarification(result: ToolResult) -> str:
    candidates = list(result.data.get("candidates") or result.entities.get("subject_candidates") or [])
    lines = ["Necesito una aclaracion para no mezclar datos de asignaturas distintas."]
    if candidates:
        lines.append("He encontrado estas opciones:")
        for item in candidates[:8]:
            name = item.get("nombre") or item.get("nombre_asignatura") or "Asignatura"
            degree = item.get("titulacion_nombre") or "titulacion no indicada"
            code = item.get("codigo") or item.get("codigo_asignatura")
            suffix = f", codigo {code}" if code else ""
            lines.append(f"- {name} ({degree}{suffix})")
    missing = ", ".join(result.missing)
    if missing:
        lines.append(f"Falta concretar: {missing}.")
    return "\n".join(lines)


def _render_schedules(rows: list[dict[str, Any]], *, question: str = "") -> str:
    normalized_question = normalize_text(question)
    focus = _schedule_focus(normalized_question)
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key = (
            str(row.get("nombre_asignatura") or row.get("asignatura") or "Asignatura"),
            str(row.get("titulacion_nombre") or row.get("titulacion") or ""),
            str(row.get("curso_academico") or ""),
        )
        grouped[key].append(row)
    lines = [_schedule_title(focus)]
    for (subject, degree, course), items in sorted(grouped.items()):
        header_parts = [subject]
        if degree:
            header_parts.append(degree)
        if course:
            header_parts.append(course)
        lines.append(f"- {' | '.join(header_parts)}:")
        if focus == "aula":
            values = _unique_non_empty(item.get("aula") for item in items)
            if values:
                lines.append(f"  - Aulas: {', '.join(values)}.")
                continue
        if focus == "dias":
            values = _unique_non_empty(item.get("dia_semana") or item.get("dia") for item in sorted(items, key=_schedule_sort_key))
            if values:
                lines.append(f"  - Dias: {', '.join(values)}.")
                continue
        if focus == "hora":
            for item in sorted(items, key=_schedule_sort_key)[:30]:
                day = item.get("dia_semana") or item.get("dia") or "Dia no indicado"
                start = item.get("hora_inicio") or item.get("hora") or "hora no indicada"
                end = item.get("hora_fin")
                suffix = f"-{end}" if end else ""
                lines.append(f"  - {day}: {start}{suffix}.")
            continue
        if focus == "turno":
            turns = []
            for turn in _unique_non_empty(item.get("turno") for item in items):
                turn_items = [item for item in items if str(item.get("turno") or "") == turn]
                days = _unique_non_empty(item.get("dia_semana") or item.get("dia") for item in sorted(turn_items, key=_schedule_sort_key))
                turns.append(f"{turn}" + (f" ({', '.join(days)})" if days else ""))
            if turns:
                lines.append(f"  - Turnos: {', '.join(turns)}.")
                continue
        for item in sorted(items, key=_schedule_sort_key)[:30]:
            lines.append(f"  - {_format_schedule_item(item)}")
    return "\n".join(lines)


def _schedule_focus(normalized_question: str) -> str:
    if "aula" in normalized_question or "donde se da" in normalized_question or "donde se imparte" in normalized_question:
        return "aula"
    if "turno" in normalized_question or "turnos" in normalized_question:
        return "turno"
    if "que dias" in normalized_question or "en que dias" in normalized_question or "dias se imparte" in normalized_question:
        return "dias"
    if "a que hora" in normalized_question or "hora empieza" in normalized_question or "hora de" in normalized_question:
        return "hora"
    return "horario"


def _schedule_title(focus: str) -> str:
    return {
        "aula": "Aulas encontradas:",
        "dias": "Dias encontrados:",
        "hora": "Horas encontradas:",
        "turno": "Turnos encontrados:",
    }.get(focus, "Horario encontrado:")


def _unique_non_empty(values) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = str(value or "").strip()
        if not text or text in seen:
            continue
        seen.add(text)
        result.append(text)
    return result


def _render_academic_context(result: ToolResult) -> str:
    data = result.data.get("context") if isinstance(result.data, dict) else {}
    if isinstance(data, dict):
        course = data.get("curso_academico") or data.get("curso_lote")
        scraped = data.get("scraped_at")
        if course:
            suffix = f" (cargado: {scraped})" if scraped else ""
            return f"El curso academico activo en la base es {course}{suffix}."
    return "No encuentro el curso academico activo en los datos disponibles."


def _render_degrees(rows: list[dict[str, Any]]) -> str:
    lines = ["Titulaciones encontradas:"]
    for row in rows[:60]:
        degree = row.get("titulacion") or row.get("name") or row.get("nombre")
        if degree:
            lines.append(f"- {degree}")
    return "\n".join(lines)


def _render_subject_count(rows: list[dict[str, Any]]) -> str:
    row = rows[0] if rows else {}
    total = row.get("total_asignaturas") or row.get("total") or row.get("count")
    if total is not None:
        return f"Total de asignaturas: {total}."
    return _render_rows("Conteo de asignaturas", rows)


def _render_calendar_count(rows: list[dict[str, Any]]) -> str:
    row = rows[0] if rows else {}
    total = row.get("total") or row.get("dias") or row.get("count")
    if total is not None:
        return f"Total de dias/eventos de calendario: {total}."
    num = row.get("num")
    if num is not None:
        day = _calendar_day_name(row.get("tipo_dia"))
        cuatri = _calendar_cuatrimestre_label(row.get("cuatrimestre"))
        course = row.get("curso_academico")
        parts = [str(num), day, "lectivos"]
        if cuatri:
            parts.append(f"en el {cuatri}")
        if course:
            parts.append(f"del curso {course}")
        return "Hay " + " ".join(part for part in parts if part) + "."
    return _render_rows("Conteo de calendario", rows)


def _render_calendar_events(rows: list[dict[str, Any]]) -> str:
    lines = ["Calendario academico:"]
    for row in rows[:40]:
        label = _calendar_event_label(row)
        start = row.get("fecha_cierre") or row.get("fecha_ini") or row.get("fecha_inicio") or row.get("fecha")
        if not start and (row.get("dia_num") or row.get("mes_texto")):
            start = _join_non_empty(row.get("dia_num"), row.get("mes_texto"))
        end = row.get("fecha_fin")
        course = row.get("curso_academico")
        if start and end:
            date = f"{start} - {end}"
        else:
            date = str(start or "fecha no disponible")
        course_text = f" ({course})" if course else ""
        weekday = _calendar_day_name(row.get("dia_semana_codigo"))
        weekday_text = f", {weekday}" if row.get("dia_semana_codigo") else ""
        lines.append(f"- {label}: {date}{weekday_text}{course_text}.")
    return "\n".join(lines)


def _calendar_event_label(row: dict[str, Any]) -> str:
    if row.get("fecha_cierre"):
        convocatoria = row.get("convocatoria") or row.get("detalle") or "convocatoria"
        return f"Cierre de actas {convocatoria}"
    if row.get("fecha_ini") or row.get("fecha_inicio"):
        detalle = row.get("detalle") or row.get("convocatoria") or "plazo"
        return f"Plazo TFE {detalle}"
    return str(row.get("detalle") or row.get("tipo_dia") or row.get("tipo") or row.get("label") or "Evento")


def _calendar_day_name(value: Any) -> str:
    return {
        "L": "lunes",
        "M": "martes",
        "X": "miercoles",
        "J": "jueves",
        "V": "viernes",
        "S": "sabado",
        "D": "domingo",
    }.get(str(value or "").strip(), str(value or "").strip())


def _calendar_cuatrimestre_label(value: Any) -> str:
    if str(value or "") == "1":
        return "primer cuatrimestre"
    if str(value or "") == "2":
        return "segundo cuatrimestre"
    return ""


def _render_exams(rows: list[dict[str, Any]], *, question: str = "") -> str:
    focus = _exam_focus(normalize_text(question))
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key = (
            str(row.get("nombre_asignatura") or row.get("asignatura") or "Asignatura"),
            str(row.get("titulacion_nombre") or row.get("titulacion") or ""),
            str(row.get("curso_academico") or ""),
        )
        grouped[key].append(row)
    lines = [_exam_title(focus)]
    for (subject, degree, course), items in sorted(grouped.items()):
        header_parts = [subject]
        if degree:
            header_parts.append(degree)
        if course:
            header_parts.append(course)
        lines.append(f"- {' | '.join(header_parts)}:")
        if focus == "aula":
            values = _unique_non_empty(item.get("aula") for item in items)
            if values:
                lines.append(f"  - Aulas: {', '.join(values)}.")
                continue
        if focus == "hora":
            for item in items[:30]:
                convocatoria = item.get("convocatoria") or "Convocatoria no indicada"
                dia = item.get("dia")
                mes = item.get("mes")
                fecha = f"{dia}/{mes}" if dia and mes else "fecha no indicada"
                hora = item.get("hora") or "hora no indicada"
                lines.append(f"  - {convocatoria}: {fecha} a las {hora}.")
            continue
        if focus == "fecha":
            for item in items[:30]:
                convocatoria = item.get("convocatoria") or "Convocatoria no indicada"
                dia = item.get("dia")
                mes = item.get("mes")
                fecha = f"{dia}/{mes}" if dia and mes else item.get("fecha") or "fecha no indicada"
                lines.append(f"  - {convocatoria}: {fecha}.")
            continue
        for item in items[:30]:
            lines.append(f"  - {_format_exam_item(item)}")
    return "\n".join(lines)


def _exam_focus(normalized_question: str) -> str:
    if "aula" in normalized_question:
        return "aula"
    if "a que hora" in normalized_question or "hora" in normalized_question:
        return "hora"
    if "cuando" in normalized_question or "fecha" in normalized_question or "fechas" in normalized_question:
        return "fecha"
    return "examen"


def _exam_title(focus: str) -> str:
    return {
        "aula": "Aulas de examen encontradas:",
        "hora": "Horas de examen encontradas:",
        "fecha": "Fechas de examen encontradas:",
    }.get(focus, "Examenes encontrados:")


def _render_guides(results: list[ToolResult], *, question: str = "") -> str:
    by_intent: dict[str, list[Evidence]] = defaultdict(list)
    signals_by_intent: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for result in results:
        by_intent[result.intent].extend(result.evidence)
        raw_signals = result.data.get("signals") if isinstance(result.data, dict) else None
        if isinstance(raw_signals, list):
            signals_by_intent[result.intent].extend(item for item in raw_signals if isinstance(item, dict))
    lines: list[str] = []
    for intent, evidence in by_intent.items():
        if intent == "professors":
            lines.extend(_render_professors(evidence))
        elif intent == "evaluation":
            lines.extend(_render_signal_section("Evaluacion", signals_by_intent[intent]) or _render_semantic_section("Evaluacion", evidence))
        elif intent == "bibliography":
            lines.extend(_render_semantic_section("Bibliografia", evidence))
        elif intent == "competencies":
            lines.extend(_render_signal_section("Competencias", signals_by_intent[intent]) or _render_semantic_section("Competencias", evidence))
        elif intent == "software_tools":
            lines.extend(_render_signal_section("Herramientas o software", signals_by_intent[intent]) or _render_semantic_section("Herramientas o software", evidence))
        elif intent == "recommendations":
            lines.extend(_render_signal_section("Recomendaciones", signals_by_intent[intent]) or _render_semantic_section("Recomendaciones", evidence))
        elif intent == "deadline_policy":
            lines.extend(_render_deadline_policy(evidence, question=question) or _render_signal_section("Plazos de interes", signals_by_intent[intent]) or _render_semantic_section("Plazos de interes", evidence))
        else:
            lines.extend(_render_semantic_section("Informacion de guia docente", evidence))
    return "\n".join(lines)


def _render_deadline_policy(evidence: list[Evidence], *, question: str) -> list[str]:
    if not evidence:
        return []
    hints = _deadline_render_hints(question)
    lines = ["Plazos de interes:"]
    seen: set[str] = set()
    for item in evidence[:8]:
        candidates = _deadline_lines(item.text, hints) if hints else []
        if not candidates:
            candidates = [_preview(item.text, limit=300)]
        for candidate in candidates[:3]:
            if not candidate or candidate in seen:
                continue
            seen.add(candidate)
            source = f" ({item.title})" if item.title else ""
            lines.append(f"- {candidate}{source}")
            if len(lines) >= 9:
                return lines
    return lines if len(lines) > 1 else []


def _deadline_render_hints(question: str) -> tuple[str, ...]:
    normalized = normalize_text(question)
    hints: list[str] = []
    mapping = (
        ("movilidad", ("movilidad", "documentacion", "documentación", "aportar", "secretaria", "cita previa")),
        ("ano de gracia", ("ano de gracia", "año de gracia", "matricula extraordinaria", "grado /icc", "master")),
        ("año de gracia", ("ano de gracia", "año de gracia", "matricula extraordinaria", "grado /icc", "master")),
        ("modificacion de matricula", ("modificacion de matricula", "modificación de matrícula", "grado nuevo ingreso", "master nuevo ingreso", "grado no nuevo ingreso")),
        ("cambio de modalidad", ("cambio de modalidad", "tiempo completo", "tiempo parcial", "nuevo ingreso", "no nuevo ingreso")),
        ("abandono", ("abandono del doble grado", "desistimiento de dobles titulos", "desistimiento de dobles títulos")),
        ("anulacion", ("anulacion de matricula", "anulación de matrícula", "devolucion", "devolución", "tasas administrativas")),
        ("cambio de grupo", ("cambio de grupo", "compensacion de grupos", "compensación de grupos", "resto de modalidades", "causas tasadas", "resolucion", "resolución")),
        ("ordinaria iii", ("convocatoria ordinaria iii", "plazo de solicitud para grado", "plazo de solicitud para master")),
        ("tribunal de compensacion", ("tribunal de compensacion", "tribunal de compensación", "convocatoria de septiembre", "plazos de resolucion", "plazos de resolución")),
        ("ampliacion de matricula", ("ampliacion de matricula", "ampliación de matrícula", "trabajo fin de grado", "trabajo fin de master", "clica")),
        ("adaptacion", ("adaptacion de titulaciones", "adaptación de titulaciones", "adaptacion de grados", "adaptación de grados")),
        ("continuan estudios", ("continuan estudios", "continúan estudios", "no estuvieron matriculados", "matricula alumnos que continuan")),
    )
    for marker, values in mapping:
        if marker in normalized:
            hints.extend(values)
    if "documentacion" in normalized:
        hints.extend(("documentacion", "documentación"))
    if "resolucion" in normalized:
        hints.extend(("resolucion", "resolución"))
    if "via" in normalized or "formalizar" in normalized:
        hints.extend(("via", "vía", "clica", "secretaria virtual"))
    return tuple(dict.fromkeys(hints))


def _deadline_lines(text: str, hints: tuple[str, ...]) -> list[str]:
    normalized_hints = tuple(normalize_text(hint) for hint in hints)
    raw_lines = re.split(r"[\n\r]+|(?<=\.)\s+|(?<=;)\s+", text)
    selected: list[str] = []
    for line in raw_lines:
        clean = " ".join(line.split()).strip(" -:;")
        normalized = normalize_text(clean)
        if clean and any(hint in normalized for hint in normalized_hints):
            selected.append(_preview(clean, limit=320))
    return selected


def _render_professors(evidence: list[Evidence]) -> list[str]:
    lines = ["Profesorado encontrado:"]
    extracted: list[str] = []
    for item in evidence:
        for line in _interesting_lines(item.text, ("profesor", "docente", "coordinador", "responsable", "departamento")):
            if line not in extracted:
                extracted.append(line)
    if extracted:
        lines.extend(f"- {line}" for line in extracted[:12])
        return lines
    if evidence:
        lines.append("- La guia recuperada esta filtrada por la asignatura, pero no he encontrado una linea clara de profesorado en los fragmentos disponibles.")
        lines.extend(f"  Fuente: {item.title}" for item in evidence[:3])
        return lines
    return []


def _render_professor_results(results: list[ToolResult], *, question: str = "") -> str:
    rows: list[dict[str, Any]] = []
    guides: list[dict[str, Any]] = []
    for result in results:
        data_rows = result.data.get("professors") if isinstance(result.data, dict) else None
        if isinstance(data_rows, list):
            rows.extend(dict(item) for item in data_rows if isinstance(item, dict))
        rows.extend(result.rows)
        raw_guides = result.data.get("guides") if isinstance(result.data, dict) else None
        if isinstance(raw_guides, list):
            guides.extend(dict(item) for item in raw_guides if isinstance(item, dict))
    rows = _unique_rows(rows)
    if rows:
        coordinator_query = _looks_coordinator_question(question)
        coordinator_rows = [row for row in rows if row.get("coordinador")]
        no_explicit_coordinator = False
        if coordinator_query:
            if coordinator_rows:
                rows = coordinator_rows
            else:
                no_explicit_coordinator = True
        grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            key = (
                str(row.get("nombre_asignatura") or "Asignatura"),
                str(row.get("titulacion_nombre") or ""),
                str(row.get("curso_academico") or ""),
            )
            grouped[key].append(row)
        lines = ["Coordinador/a encontrado:" if coordinator_query and not no_explicit_coordinator else "Profesorado encontrado:"]
        for (subject, degree, course), items in sorted(grouped.items()):
            header_parts = [subject]
            if degree:
                header_parts.append(degree)
            if course:
                header_parts.append(course)
            lines.append(f"- {' | '.join(header_parts)}:")
            for item in items[:30]:
                lines.append(f"  - {_format_professor_item(item)}")
        if no_explicit_coordinator:
            lines.append("No se detecto un coordinador marcado explicitamente en la guia recuperada.")
        return "\n".join(lines)
    raw_guides = [item for item in guides if item.get("raw_block")]
    if raw_guides:
        lines = ["Profesorado encontrado en la guia, pero sin estructura fiable:"]
        for item in raw_guides[:4]:
            subject = item.get("nombre_asignatura") or "Asignatura"
            course = item.get("curso_academico") or ""
            title = f"{subject} ({course})" if course else str(subject)
            lines.append(f"- {title}: {_preview(str(item.get('raw_block') or ''), limit=420)}")
        return "\n".join(lines)
    return ""


def _looks_coordinator_question(question: str) -> bool:
    normalized = normalize_text(question)
    tokens = set(normalized.split())
    return (
        bool(tokens & {"coordinador", "coordinadora", "coordinadores", "coordina"})
        or "quien coordina" in normalized
        or "quien es el coordinador" in normalized
        or "quien es la coordinadora" in normalized
    )


def _format_professor_item(row: dict[str, Any]) -> str:
    name = str(row.get("nombre") or "Profesor/a no indicado")
    suffixes = []
    if row.get("coordinador"):
        suffixes.append("coordinador/a")
    if row.get("email"):
        suffixes.append(str(row["email"]))
    if row.get("telefono"):
        suffixes.append(f"tel. {row['telefono']}")
    if row.get("despacho"):
        suffixes.append(f"despacho {row['despacho']}")
    return f"{name} ({', '.join(suffixes)})." if suffixes else f"{name}."


def _render_semantic_section(title: str, evidence: list[Evidence]) -> list[str]:
    if not evidence:
        return []
    lines = [f"{title}:"]
    seen: set[str] = set()
    for item in evidence[:6]:
        preview = _preview(item.text)
        if not preview or preview in seen:
            continue
        seen.add(preview)
        source = f" ({item.title})" if item.title else ""
        lines.append(f"- {preview}{source}")
    return lines


def _render_signal_section(title: str, signals: list[dict[str, Any]]) -> list[str]:
    if not signals:
        return []
    lines = [f"{title}:"]
    seen: set[str] = set()
    for signal in signals[:10]:
        value = _preview(str(signal.get("value") or ""), limit=360)
        if not value or value in seen:
            continue
        seen.add(value)
        evidence = signal.get("evidence")
        source = f" ({evidence})" if evidence else ""
        lines.append(f"- {value}{source}")
    return lines


def _render_subjects(rows: list[dict[str, Any]]) -> str:
    lines = ["Asignaturas encontradas:"]
    notices = list(dict.fromkeys(str(row.get("aviso") or "").strip() for row in rows if row.get("aviso")))
    for notice in notices:
        lines.append(f"Nota: {notice}")
    for row in rows[:40]:
        subject = row.get("nombre_asignatura") or row.get("asignatura") or row.get("nombre")
        degree = row.get("titulacion_nombre") or row.get("titulacion")
        course = row.get("curso")
        parts = [str(subject)] if subject else []
        if degree:
            parts.append(str(degree))
        if course:
            parts.append(f"curso {course}")
        if parts:
            lines.append(f"- {' | '.join(parts)}")
    return "\n".join(lines)


def _render_rows(title: str, rows: list[dict[str, Any]]) -> str:
    lines = [f"{title}:"]
    for row in rows[:30]:
        rendered = _format_row(row)
        if rendered:
            lines.append(f"- {rendered}")
    return "\n".join(lines)


def _render_comparison(rows: list[dict[str, Any]]) -> str:
    if any(row.get("curso_academico") for row in rows):
        return _render_academic_course_comparison(rows)
    lines = ["Comparacion:"]
    for row in rows[:12]:
        group = row.get("grupo") or "Elemento"
        values = row.get("valores")
        lines.append(f"- {group}:")
        if isinstance(values, list) and values:
            for value in values[:5]:
                lines.append(f"  - {value}")
        else:
            rendered = _format_row(row)
            if rendered:
                lines.append(f"  - {rendered}")
    return "\n".join(lines)


def _render_academic_course_comparison(rows: list[dict[str, Any]]) -> str:
    lines = ["Comparacion por curso academico:"]
    meaningful_values: list[tuple[str, str]] = []
    for row in sorted(rows, key=lambda item: str(item.get("curso_academico") or item.get("grupo") or ""))[:20]:
        course = row.get("curso_academico") or row.get("grupo") or "Curso no indicado"
        values = row.get("valores")
        lines.append(f"- {course}:")
        if isinstance(values, list) and values:
            for value in values[:8]:
                text = str(value)
                if "Sin evidencia recuperada" in text:
                    lines.append("  - No hay datos recuperados para este curso academico.")
                    continue
                lines.append(f"  - {text}")
                meaningful_values.append((str(course), text))
        else:
            rendered = _format_row(row)
            if rendered:
                lines.append(f"  - {rendered}")
                meaningful_values.append((str(course), rendered))
    courses_with_data = {course for course, _value in meaningful_values}
    if len(courses_with_data) >= 2 and len({value for _course, value in meaningful_values}) <= 1:
        lines.append("Resumen: no se aprecian diferencias claras en los datos recuperados.")
    elif len(courses_with_data) >= 2:
        lines.append("Resumen: hay diferencias o cambios entre cursos en los datos recuperados; revisa cada bloque anual anterior.")
    return "\n".join(lines)


def _render_ranked(rows: list[dict[str, Any]]) -> str:
    lines = ["Resultados ordenados:"]
    for index, row in enumerate(rows[:30], start=1):
        rendered = _format_row(row)
        if rendered:
            lines.append(f"{index}. {rendered}")
    return "\n".join(lines)


def _empty_answer(question: str, coverage: CoverageReport, results: list[ToolResult]) -> str:
    actionable = _actionable_empty_summary(results)
    if actionable:
        return actionable
    reason = _user_facing_empty_reason(question, coverage, results)
    base = "No encuentro informacion suficiente para responder con los datos disponibles."
    return f"{base} {reason}".strip()


def _user_facing_empty_reason(question: str, coverage: CoverageReport, results: list[ToolResult]) -> str:
    if _has_unresolved_subject(results):
        return "No he podido identificar con seguridad la asignatura."
    if looks_academic_course_comparison(question):
        requested_courses = _requested_academic_courses(results)
        if requested_courses:
            return "No he encontrado evidencias suficientes para todos los cursos solicitados."
        return "No he encontrado evidencias suficientes para comparar esos cursos."
    if any(result.tool == "compare" or result.result_type == "comparison" for result in results):
        return "No he encontrado evidencias suficientes para hacer la comparacion."
    return ""


def _user_facing_partial_note(question: str, results: list[ToolResult]) -> str:
    if looks_academic_course_comparison(question):
        retrieval_missing_courses = _retrieval_missing_academic_courses(results)
        if retrieval_missing_courses:
            return "No puedo completar la comparacion porque faltan datos para uno o mas cursos."
        source_missing_courses = _source_missing_academic_courses(results)
        if source_missing_courses:
            return ""
        return "No puedo completar la comparacion con todos los detalles porque faltan datos recuperados."
    if any(result.coverage == "partial" or result.status == "partial" for result in results):
        return "La respuesta puede estar incompleta porque faltan algunos datos en las fuentes disponibles."
    return ""


def _actionable_empty_summary(results: list[ToolResult]) -> str | None:
    for result in results:
        if result.result_type not in {"insufficient", "no_evidence"}:
            continue
        summary = str(result.summary or "").strip()
        if summary and (
            "No encuentro" in summary
            or "Si aparece en otros cursos" in summary
        ):
            return summary
        if "No se encontro una entidad academica compatible" in summary:
            return "No he podido identificar con seguridad la asignatura."
    return None


def _has_unresolved_subject(results: list[ToolResult]) -> bool:
    for result in results:
        missing = {normalize_text(str(item)) for item in result.missing}
        if "asignatura" in missing:
            return True
        if result.tool == "resolve_entities" and result.quality == "none":
            return True
        entity_status = str(result.entities.get("entity_status") or result.data.get("entity_status") or "")
        if entity_status == "unresolved":
            return True
    return False


def _requested_academic_courses(results: list[ToolResult]) -> list[str]:
    courses: list[str] = []
    for result in results:
        raw = result.data.get("requested_academic_courses") if isinstance(result.data, dict) else None
        if isinstance(raw, list):
            courses.extend(str(item) for item in raw if item)
    return list(dict.fromkeys(courses))


def _missing_academic_courses(results: list[ToolResult]) -> list[str]:
    courses = _retrieval_missing_academic_courses(results) or _source_missing_academic_courses(results)
    return courses


def _source_missing_academic_courses(results: list[ToolResult]) -> list[str]:
    return _course_list_from_results(results, "source_missing_academic_courses")


def _retrieval_missing_academic_courses(results: list[ToolResult]) -> list[str]:
    return _course_list_from_results(results, "retrieval_missing_academic_courses")


def _course_list_from_results(results: list[ToolResult], key: str) -> list[str]:
    courses: list[str] = []
    for result in results:
        raw = result.data.get(key) if isinstance(result.data, dict) else None
        if isinstance(raw, list):
            courses.extend(str(item) for item in raw if item)
    return list(dict.fromkeys(courses))


def _sanitize_user_visible_answer(text: str) -> str:
    cleaned = str(text or "").strip()
    if not cleaned:
        return cleaned
    cleaned = re.sub(r"\s*Falta:\s*[^.]+\.?", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*Cobertura\s+(?:insufficient|partial|complete):\s*[^.]+\.?", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*coverage\s+(?:insufficient|partial|complete):\s*[^.]+\.?", "", cleaned, flags=re.IGNORECASE)
    replacements = {
        "insufficient": "insuficiente",
        "partial": "parcial",
        "complete": "completa",
    }
    # Remove raw internal labels if any survived in a short generated fallback.
    for raw in ("comparison", "aggregate", "operator", "tool=", "result_type", "missing_academic_courses"):
        cleaned = re.sub(rf"\b{re.escape(raw)}\b", "", cleaned, flags=re.IGNORECASE)
    for raw, public in replacements.items():
        cleaned = re.sub(rf"\b{raw}\b", public, cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\s+\.", ".", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _schedule_sort_key(row: dict[str, Any]) -> tuple[str, str, str]:
    return (
        str(row.get("dia_semana") or row.get("dia") or ""),
        str(row.get("hora_inicio") or row.get("hora") or ""),
        str(row.get("turno") or ""),
    )


def _format_schedule_item(row: dict[str, Any]) -> str:
    day = row.get("dia_semana") or row.get("dia") or "Dia no indicado"
    start = row.get("hora_inicio") or row.get("hora_ini") or row.get("hora") or ""
    end = row.get("hora_fin") or ""
    time = f"{start}-{end}" if start and end else str(start or "hora no indicada")
    turno = f", turno {row.get('turno')}" if row.get("turno") else ""
    aula = f", aula {row.get('aula')}" if row.get("aula") else ""
    grupo = f", grupo {row.get('grupo')}" if row.get("grupo") else ""
    return f"{day}: {time}{turno}{grupo}{aula}."


def _format_exam_item(row: dict[str, Any]) -> str:
    convocatoria = row.get("convocatoria") or "Convocatoria no indicada"
    dia = row.get("dia")
    mes = row.get("mes")
    fecha = row.get("fecha") or row.get("fecha_cierre") or row.get("fecha_ini") or (f"{dia}/{mes}" if dia and mes else "fecha no indicada")
    hora = f" a las {row.get('hora')}" if row.get("hora") else ""
    aula = f", aula {row.get('aula')}" if row.get("aula") else ""
    tipo = f" ({row.get('tipo_examen')})" if row.get("tipo_examen") else ""
    return f"{convocatoria}{tipo}: {fecha}{hora}{aula}."


def _interesting_lines(text: str, needles: tuple[str, ...]) -> list[str]:
    lines = re.split(r"[\n\r]+|(?<=\.)\s+", text)
    selected = []
    for line in lines:
        clean = " ".join(line.split()).strip(" -:;")
        normalized = clean.lower()
        if clean and any(needle in normalized for needle in needles):
            selected.append(_preview(clean, limit=260))
    return selected


def _preview(text: str, *, limit: int = 360) -> str:
    clean = " ".join(text.split())
    if len(clean) > limit:
        return clean[: limit - 3].rstrip() + "..."
    return clean


def _format_row(row: dict[str, Any]) -> str:
    parts = []
    for key, value in row.items():
        if value in (None, ""):
            continue
        parts.append(f"{key}: {value}")
    return ", ".join(parts)


def _join_non_empty(*parts: Any, separator: str = " ") -> str:
    return separator.join(str(part) for part in parts if part not in (None, ""))

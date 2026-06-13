# Genera respuestas extractivas a partir del paquete de retrieval.
# Sirve como fallback seguro cuando no se usa LLM o este falla.
# chat_service.py usa dos variantes: una diagnostica para CLI y otra publica
# para API/LLM fallback sin rutas, filtros ni puntuaciones internas.

from rag_app.retrieval import RetrievalBundle
from rag_app.tabular import TabularResult
from rag_app.vector_store import SemanticHit


DEFAULT_TABULAR_SUMMARY_ROWS = 20
DEFAULT_CALENDAR_SUMMARY_ROWS = 60


def format_row(row) -> str:
    # Formatea filas tabulares genericas cuando no hay formateador especializado.
    if isinstance(row, dict):
        items = row.items()
    else:
        items = dict(row).items()
    return ", ".join(f"{key}: {value}" for key, value in items if value not in (None, ""))


def build_answer(question: str, tabular: list[TabularResult], semantic: list[SemanticHit]) -> str:
    # Funcion legacy para el vector_store sqlite antiguo; el flujo moderno usa RetrievalBundle.
    lines = [f"Pregunta: {question}", ""]
    if tabular:
        lines.append("Datos tabulares recuperados:")
        for result in tabular:
            lines.append(f"- {result.title}")
            for row in result.rows[:6]:
                lines.append(f"  - {format_row(row)}")
        lines.append("")
    if semantic:
        lines.append("Contexto semantico recuperado:")
        for hit in semantic[:4]:
            preview = " ".join(hit.text.split())[:450]
            lines.append(f"- score={hit.score:.3f} fuente={hit.relative_path}")
            lines.append(f"  {preview}")
        lines.append("")
    if not tabular and not semantic:
        lines.append("No he encontrado contexto suficiente en la base actual.")
    else:
        lines.append(
            "Respuesta provisional: usa los datos anteriores como contexto recuperado. "
            "El siguiente paso natural es conectar aqui un LLM para redactar una respuesta final "
            "citando estas fuentes."
        )
    return "\n".join(lines)


def build_answer_from_retrieval(bundle: RetrievalBundle) -> str:
    # Esta respuesta conserva detalles internos utiles para depuracion CLI.
    if bundle.clarification:
        return _format_clarification_answer(bundle)

    lines = [f"Pregunta: {bundle.question}", ""]
    if bundle.has_results:
        lines.append(_opening_summary(bundle))
        lines.append("")
    lines.append(
        f"Ruta elegida: {bundle.route.route} "
        f"(confidence={bundle.route.confidence:.2f}, "
        f"tabular_score={bundle.route.tabular_score}, semantic_score={bundle.route.semantic_score})"
    )
    if bundle.semantic_where:
        lines.append(f"Filtro semantico aplicado: {bundle.semantic_where}")
    for reason in bundle.semantic_filter_reasons:
        lines.append(f"- {reason}")
    for reason in bundle.route.reasons:
        lines.append(f"- {reason}")
    lines.append("")
    if bundle.tabular:
        lines.append("Datos tabulares recuperados:")
        for item in bundle.tabular:
            lines.append(f"- {item.title}")
            for summary in _summarize_tabular_rows(item.title, item.rows):
                lines.append(f"  - {summary}")
        lines.append("")
    if bundle.semantic:
        lines.append("Contexto semantico recuperado:")
        for item in bundle.semantic[:5]:
            lines.append(f"- {_summarize_semantic_item(item)}")
        lines.append("")
    if not bundle.has_results:
        lines.append("No he encontrado contexto suficiente en la base actual.")
    else:
        lines.append(
            "Respuesta provisional: la evidencia anterior es el contexto recuperado más relevante "
            "sin pasar todavía por un LLM generativo."
        )
    return "\n".join(lines)


def build_public_answer_from_retrieval(bundle: RetrievalBundle) -> str:
    # Variante limpia para usuario final, sin rutas, filtros ni puntuaciones.
    if bundle.clarification:
        return _format_clarification_answer(bundle)
    if not bundle.has_results:
        document_type = _requested_document_type(bundle)
        if document_type == "normativa":
            return "No encuentro normativa suficiente para responder con los datos disponibles."
        if document_type == "plazo_interes":
            return "No encuentro plazos de interés suficientes para responder con los datos disponibles."
        return (
            "No encuentro información suficiente para responder a esa pregunta con los datos disponibles. "
            "Prueba a reformularla indicando la asignatura, la titulación o el curso académico."
        )

    lines: list[str] = []
    if bundle.tabular:
        lines.extend(_public_tabular_lines(bundle))
    if bundle.semantic:
        lines.extend(_public_semantic_lines(bundle))

    missing = _missing_context_messages(bundle)
    if missing:
        if lines:
            lines.append("")
        lines.extend(missing)
    if not lines:
        return (
            "No encuentro información suficiente para responder a esa pregunta con los datos disponibles. "
            "Prueba a reformularla con más detalle."
        )
    return "\n".join(lines).strip()


def _format_clarification_answer(bundle: RetrievalBundle) -> str:
    # Mensaje de aclaracion compartido por salida publica y diagnostica.
    clarification = bundle.clarification
    if clarification is None:
        return ""
    subject = clarification.options[0].nombre_asignatura if clarification.options else "la asignatura"
    lines = [
        f"Necesito que elijas una de las siguientes titulaciones para poder responder a tu pregunta sobre {subject}:",
        "",
    ]
    for option in clarification.options:
        detail = _join_non_empty(
            option.titulacion_nombre,
            option.curso_academico,
            f"codigo {option.codigo_asignatura}",
            separator=" | ",
        )
        lines.append(f"- {detail}")
    return "\n".join(lines)


def _public_tabular_lines(bundle: RetrievalBundle) -> list[str]:
    # Salida tabular final: usa formateadores especificos para horarios/examenes
    # y evita exponer nombres de tablas o campos internos.
    lines: list[str] = []
    for item in bundle.tabular:
        if "Horarios" in item.title:
            lines.append("Horario y aula encontrados:")
            for row in item.rows[:8]:
                lines.append(f"- {_format_schedule_row_public(row)}")
        elif "Examenes" in item.title:
            lines.append("Exámenes encontrados:")
            row_limit = _tabular_summary_row_limit(item.title)
            lines.extend(_format_exam_rows_grouped(item.rows[:row_limit]))
        elif "Asignaturas" in item.title:
            lines.append("Asignaturas encontradas:")
            for row in item.rows[:20]:
                lines.append(f"- {_format_subject_row(row)}")
        else:
            lines.append(item.title + ":")
            for row in item.rows[:12]:
                rendered = format_row(row)
                if rendered:
                    lines.append(f"- {rendered}")
    return lines


def _public_semantic_lines(bundle: RetrievalBundle) -> list[str]:
    # Salida semantica extractiva: resume los chunks recuperados con metadatos utiles
    # pero sin scores ni etiquetas internas.
    lines = [_semantic_group_label(bundle.semantic) + ":"]
    for item in bundle.semantic[:5]:
        subject = item.metadata.get("nombre_asignatura") or item.metadata.get("title") or item.title
        section = item.metadata.get("seccion") or "contenido"
        course = item.metadata.get("curso_academico")
        source_url = item.metadata.get("source_url")
        preview = " ".join(item.text.split())
        if len(preview) > 650:
            preview = preview[:647].rstrip() + "..."
        details = _join_non_empty(section, course, source_url, separator=" | ")
        lines.append(f"- {subject} ({details}): {preview}")
    return lines


def _missing_context_messages(bundle: RetrievalBundle) -> list[str]:
    # Informa que parte de una ruta hibrida quedo sin contexto.
    messages: list[str] = []
    route = bundle.route.route
    if route in {"semantic", "hybrid"} and bundle.route.semantic_score > 0 and not bundle.semantic:
        document_type = _requested_document_type(bundle)
        if document_type == "normativa":
            messages.append("No encuentro normativa suficiente para responder con los datos disponibles.")
        elif document_type == "plazo_interes":
            messages.append("No encuentro plazos de interés suficientes para responder con los datos disponibles.")
        else:
            messages.append("No encuentro información de la guía docente para responder a la parte de evaluación o contenido.")
    if route in {"tabular", "hybrid"} and bundle.route.tabular_score > 0 and not bundle.tabular:
        messages.append("No encuentro datos tabulares para responder a la parte de horario, aula, fecha o listado.")
    return messages


def _opening_summary(bundle: RetrievalBundle) -> str:
    # Resumen diagnostico para CLI: ayuda a saber si el retrieval encontro algo.
    if bundle.clarification:
        return "He detectado una asignatura ambigua y necesito que el usuario elija una titulacion."
    if bundle.route.route == "tabular":
        return _tabular_opening(bundle)
    if bundle.route.route == "semantic":
        return _semantic_opening(bundle)
    return _hybrid_opening(bundle)


def _tabular_opening(bundle: RetrievalBundle) -> str:
    total_rows = sum(len(item.rows) for item in bundle.tabular)
    if not bundle.tabular:
        return "La pregunta parece tabular, pero no he encontrado filas relevantes en la base actual."
    top_titles = ", ".join(item.title.lower() for item in bundle.tabular[:2])
    return (
        f"He encontrado {total_rows} filas tabulares relevantes repartidas en {len(bundle.tabular)} bloques "
        f"({top_titles})."
    )


def _semantic_opening(bundle: RetrievalBundle) -> str:
    if not bundle.semantic:
        return "La pregunta parece semántica, pero no he encontrado fragmentos relevantes en el índice actual."
    subjects = []
    for item in bundle.semantic[:3]:
        subject = item.metadata.get("nombre_asignatura")
        if subject and subject not in subjects:
            subjects.append(subject)
    if subjects:
        subject_text = ", ".join(str(subject) for subject in subjects[:3])
        return f"He encontrado {len(bundle.semantic)} fragmentos semánticos relevantes, sobre todo de {subject_text}."
    return f"He encontrado {len(bundle.semantic)} fragmentos semánticos relevantes."


def _semantic_group_label(items) -> str:
    # Ajusta el encabezado publico al tipo documental recuperado.
    types = {str(item.metadata.get("document_type") or "guia_docente") for item in items}
    if types == {"guia_docente"}:
        return "Información de la guía docente encontrada"
    if types == {"normativa"}:
        return "Normativa encontrada"
    if types == {"plazo_interes"}:
        return "Plazos de interés encontrados"
    return "Información semántica encontrada"


def _requested_document_type(bundle: RetrievalBundle) -> str | None:
    # Lee el document_type desde el where Chroma para personalizar mensajes sin resultados.
    where = bundle.semantic_where or {}
    if isinstance(where, dict):
        if "document_type" in where:
            return str(where["document_type"])
        for condition in where.get("$and", []):
            if isinstance(condition, dict) and "document_type" in condition:
                return str(condition["document_type"])
    return None


def _hybrid_opening(bundle: RetrievalBundle) -> str:
    tabular_rows = sum(len(item.rows) for item in bundle.tabular)
    semantic_hits = len(bundle.semantic)
    if bundle.tabular and bundle.semantic:
        return (
            f"He encontrado contexto en ambas fuentes: {tabular_rows} filas tabulares y "
            f"{semantic_hits} fragmentos semánticos."
        )
    if bundle.tabular:
        return _tabular_opening(bundle)
    if bundle.semantic:
        return _semantic_opening(bundle)
    return "La pregunta parecía híbrida, pero no he encontrado contexto suficiente en ninguna fuente."


def _summarize_tabular_rows(title: str, rows: list[dict]) -> list[str]:
    # Version de depuracion: muestra mas filas para listados relevantes y resume excedentes.
    summaries = []
    row_limit = _tabular_summary_row_limit(title)
    for row in rows[:row_limit]:
        if "Examenes" in title:
            summaries.append(_format_exam_row(row))
        elif "Horarios" in title:
            summaries.append(_format_schedule_row(row))
        elif title in {"Dias festivos", "Dias no lectivos"}:
            summaries.append(_format_calendar_day_row(row))
        elif "Asignaturas" in title:
            summaries.append(_format_subject_row(row))
        elif "Resumen de la base tabular" in title:
            summaries.append(_format_count_row(row))
        else:
            summaries.append(format_row(row))
    if len(rows) > row_limit:
        summaries.append(f"... {len(rows) - row_limit} filas adicionales no mostradas")
    return summaries


def _tabular_summary_row_limit(title: str) -> int:
    if title in {
        "Asignaturas encontradas",
        "Asignaturas relacionadas",
        "Titulaciones encontradas",
        "Plazos TFE",
    }:
        return DEFAULT_TABULAR_SUMMARY_ROWS
    if title in {
        "Dias festivos",
        "Dias no lectivos",
    }:
        return DEFAULT_CALENDAR_SUMMARY_ROWS
    if title == "Examenes encontrados":
        return DEFAULT_CALENDAR_SUMMARY_ROWS
    return 12


def _format_exam_row(row: dict) -> str:
    prefix = _join_non_empty(row.get("codigo"), row.get("asignatura"), separator=" - ")
    titulacion = row.get("titulacion")
    detail = _join_non_empty(row.get("convocatoria"), row.get("tipo_examen"), separator=", ")
    when = _join_non_empty(_format_day_month(row.get("dia"), row.get("mes")), row.get("hora"), separator=" ")
    place = row.get("aula")
    parts = [prefix]
    if titulacion:
        parts.append(f"({titulacion})")
    tail = _join_non_empty(detail, when, place, separator=" | ")
    if tail:
        parts.append(f": {tail}")
    return "".join(str(part) for part in parts if part)


def _format_exam_rows_grouped(rows: list[dict]) -> list[str]:
    # Agrupa por convocatoria para que listados largos de examenes sean legibles.
    lines: list[str] = []
    current_convocatoria = None
    for row in rows:
        convocatoria = row.get("convocatoria")
        if convocatoria != current_convocatoria:
            current_convocatoria = convocatoria
            header = _format_exam_convocatoria_header(convocatoria)
            if header:
                if lines:
                    lines.append("")
                lines.append(header)
        lines.append(f"- {_format_exam_row_public(row)}")
    return lines


def _format_exam_convocatoria_header(convocatoria) -> str | None:
    if convocatoria in (None, ""):
        return None
    parts = [part.strip() for part in str(convocatoria).split("/") if part.strip()]
    if len(parts) == 2:
        return f"Convocatoria de {parts[0].lower()} - {parts[1]}:"
    return f"{convocatoria}:"


def _format_exam_row_public(row: dict) -> str:
    # Formato compacto que llm.py tambien exige en su prompt para no perder filas.
    subject = str(row.get("asignatura") or row.get("codigo") or "").strip()
    when = _join_non_empty(_format_day_month(row.get("dia"), row.get("mes")), row.get("hora"), separator=" a las ")
    place = row.get("aula")
    detail = _join_non_empty(when, f"aula {place}" if place else None, separator=", ")
    if detail:
        return f"{subject}: {detail}"
    return subject or format_row(row)


def _format_schedule_row(row: dict) -> str:
    prefix = _join_non_empty(row.get("codigo"), row.get("asignatura"), separator=" - ")
    titulacion = row.get("titulacion")
    slot = _join_non_empty(
        _join_non_empty("C" + str(row.get("cuatrimestre")) if row.get("cuatrimestre") else None, row.get("dia_semana")),
        _join_non_empty(row.get("hora_inicio"), row.get("hora_fin"), separator="-"),
        row.get("turno"),
        row.get("aula"),
        separator=" | ",
    )
    parts = [prefix]
    if titulacion:
        parts.append(f" ({titulacion})")
    if slot:
        parts.append(f": {slot}")
    return "".join(str(part) for part in parts if part)


def _format_schedule_row_public(row: dict) -> str:
    # Horarios de clase: evita cualquier lenguaje de convocatoria/examen.
    subject = str(row.get("asignatura") or row.get("codigo") or "").strip()
    slot = _join_non_empty(
        row.get("dia_semana"),
        _join_non_empty(row.get("hora_inicio"), row.get("hora_fin"), separator="-"),
    )
    details = _join_non_empty(row.get("turno"), f"aula {row.get('aula')}" if row.get("aula") else None, separator=", ")
    if slot and details:
        return f"{subject}: {slot}, {details}"
    if slot:
        return f"{subject}: {slot}"
    return subject or format_row(row)


def _format_subject_row(row: dict) -> str:
    prefix = _join_non_empty(row.get("codigo"), row.get("nombre"), separator=" - ")
    titulacion = row.get("titulacion")
    detail = _join_non_empty(
        "curso " + str(row.get("curso")) if row.get("curso") not in (None, "") else None,
        str(row.get("creditos")) + " créditos" if row.get("creditos") not in (None, "") else None,
        separator=", ",
    )
    parts = [prefix]
    if titulacion:
        parts.append(f" ({titulacion})")
    if detail:
        parts.append(f": {detail}")
    return "".join(str(part) for part in parts if part)


def _format_count_row(row: dict) -> str:
    return _join_non_empty(row.get("tabla"), row.get("total"), separator=": ")


def _format_calendar_day_row(row: dict) -> str:
    date = _join_non_empty(row.get("dia_num"), row.get("mes_texto"))
    detail = _join_non_empty(row.get("dia_semana_codigo"), row.get("tipo_dia"), separator=", ")
    return _join_non_empty(date, detail, row.get("curso_academico"), separator=" | ")


def _summarize_semantic_item(item) -> str:
    # Resumen diagnostico con score/source_url para evaluar retrieval desde CLI.
    subject = item.metadata.get("nombre_asignatura") or item.metadata.get("title") or "Documento"
    seccion = item.metadata.get("seccion") or "Contenido"
    titulacion = item.metadata.get("titulacion_nombre") or ""
    course = item.metadata.get("curso_academico") or ""
    preview = " ".join(item.text.split())[:520]
    source_url = item.metadata.get("source_url") or ""
    header = _join_non_empty(str(subject), str(seccion), separator=" | ")
    if titulacion:
        header = f"{header} | {titulacion}"
    if course:
        header = f"{header} | {course}"
    tail = f"score={item.score:.3f}"
    if source_url:
        tail = f"{tail} | {source_url}"
    return f"{header} | {tail}\n  {preview}"


def _format_day_month(day, month) -> str | None:
    if day in (None, "") and month in (None, ""):
        return None
    if day in (None, ""):
        return str(month)
    if month in (None, ""):
        return str(day)
    return f"{day}/{month}"


def _join_non_empty(*parts, separator: str = " ") -> str:
    values = [str(part) for part in parts if part not in (None, "")]
    return separator.join(values)

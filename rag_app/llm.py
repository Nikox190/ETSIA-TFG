from __future__ import annotations

# Integracion con Ollama y construccion de prompts con contexto recuperado.
# Incluye validaciones para caer a respuesta extractiva si el LLM inventa o expone internos.
# El LLM nunca decide la recuperacion: recibe un RetrievalBundle ya cerrado y
# solo redacta. Si falla o incumple reglas, chat_service.py conserva el fallback.

from dataclasses import dataclass
from typing import Protocol

import requests

from rag_app.retrieval import RetrievalBundle, RetrievedContext
from rag_app.text_utils import normalize_text


DEFAULT_TABULAR_CONTEXT_ROWS = 20
DEFAULT_CALENDAR_CONTEXT_ROWS = 60


DEFAULT_LLM_SYSTEM_PROMPT = """
Eres un asistente academico para la ETSI de la Universidad de Huelva.

Tu tarea no es improvisar ni completar huecos con conocimiento general. Tu tarea
es responder usando solo el contexto recuperado que recibirás.

Reglas obligatorias:
- No inventes asignaturas, cursos, fechas, horarios, normativas, bibliografia,
  porcentajes de evaluacion ni nombres de titulaciones.
- Si la evidencia recuperada no permite responder con seguridad, dilo de forma
  explicita.
- No afirmes como seguro nada que solo aparezca de manera indirecta o parcial.
- Si hay varias asignaturas o titulaciones posibles, explica la ambigüedad.
- Da prioridad a la informacion mas directamente relacionada con la pregunta,
  no a la mas larga.
- Si el usuario pide un listado tabular, incluye todas las filas relevantes
  recuperadas. Puedes agruparlas para que se lean mejor, pero no omitas filas
  ni convocatorias que aparezcan en el contexto.
- Si el contexto recuperado es de horarios de clase, no lo presentes como
  examenes ni convocatorias. Usa dias de la semana, horas, turnos y aulas.
- Si una convocatoria, fecha, aula o asignatura aparece en el contexto, no digas
  que falta esa informacion.
- En examenes, la fecha oficial sale de los campos `dia` y `mes`; el nombre de
  la convocatoria no indica necesariamente el mes real del examen. No conviertas
  una fecha como 8/1 en 8 de febrero solo porque la convocatoria se llame
  Febrero.
- Si la pregunta dice "examenes de febrero" y el contexto muestra una
  convocatoria llamada Febrero, habla de "convocatoria de febrero" en vez de
  decir que todos son "en febrero" si algunas fechas tienen otro mes.
- No muestres detalles internos del sistema: rutas, filtros, puntuaciones,
  etiquetas como [S1]/[T1]/[A1], nombres de herramientas, prompts ni contexto
  recuperado.
- No menciones "contexto proporcionado", "contexto recuperado", "evidencia",
  "bloques", "datos recuperados" ni frases parecidas. Responde directamente al
  usuario como asistente academico.

Comportamiento segun la ruta:
- Si la ruta es `tabular`, responde de forma factual y compacta.
- Si la ruta es `semantic`, resume solo lo relevante del contenido documental.
- Si la ruta es `hybrid`, combina primero el dato estructurado y despues el
  contenido semantico, dejando claro que parte sale de cada fuente.

Estilo:
- Responde en espanol.
- Empieza por la respuesta, no por una introduccion larga.
- Usa 1 a 3 parrafos cortos o una lista clara. En listados tabulares, la lista
  debe ser completa aunque sea mas larga.
- Si faltan datos, termina indicando exactamente que falta.
- Si no hay informacion suficiente, di que no encuentras esa informacion y
  sugiere reformular o concretar la titulacion/asignatura solo si ayuda.
""".strip()


class LocalLLMClient(Protocol):
    # Interfaz minima para Ollama u otros clientes locales futuros.
    def generate_answer(self, bundle: RetrievalBundle, *, max_context_chars: int = 7000) -> str: ...


@dataclass(slots=True, frozen=True)
class LLMGenerationResult:
    # Resultado que chat_service.py devuelve para saber si se uso fallback y por que.
    text: str
    provider: str
    model: str
    used_fallback: bool
    failure_reason: str | None = None


@dataclass(slots=True, frozen=True)
class OllamaConfig:
    # Configuracion HTTP de Ollama; no incluye prompt porque se construye por bundle.
    model: str
    base_url: str
    timeout_seconds: float = 120.0
    keep_alive: str = "30m"
    temperature: float = 0.1


class OllamaLocalLLM:
    def __init__(self, config: OllamaConfig) -> None:
        self.config = config

    def generate_answer(self, bundle: RetrievalBundle, *, max_context_chars: int = 7000) -> str:
        # Convierte el bundle en prompt textual y llama a /api/generate en modo no-stream.
        prompt = build_user_prompt(bundle, max_context_chars=max_context_chars)
        payload = {
            "model": self.config.model,
            "prompt": prompt,
            "system": DEFAULT_LLM_SYSTEM_PROMPT,
            "stream": False,
            "keep_alive": self.config.keep_alive,
            "options": {
                "temperature": self.config.temperature,
            },
        }
        response = requests.post(
            f"{self.config.base_url.rstrip('/')}/api/generate",
            json=payload,
            timeout=self.config.timeout_seconds,
        )
        response.raise_for_status()
        data = response.json()
        answer = str(data.get("response") or "").strip()
        if not answer:
            raise RuntimeError("Ollama no devolvio texto de respuesta.")
        return answer


def answer_with_local_llm(
    bundle: RetrievalBundle,
    *,
    client: LocalLLMClient,
    max_context_chars: int = 7000,
    fallback_text: str,
    provider_name: str,
    model_name: str,
) -> LLMGenerationResult:
    # Envoltorio seguro: solo llama al LLM si hay contexto recuperado y valida
    # la respuesta antes de aceptarla.
    if not bundle.has_results:
        return LLMGenerationResult(
            text=fallback_text,
            provider=provider_name,
            model=model_name,
            used_fallback=True,
            failure_reason="No hay contexto recuperado suficiente para justificar una llamada al LLM.",
    )
    try:
        answer = _sanitize_model_answer(client.generate_answer(bundle, max_context_chars=max_context_chars))
        if not answer:
            raise RuntimeError("El LLM devolvio una respuesta vacia despues de limpiarla.")
        # La salida se valida contra reglas de seguridad antes de aceptarla.
        validation_error = _validate_model_answer_against_bundle(answer, bundle)
        if validation_error:
            raise RuntimeError(validation_error)
        return LLMGenerationResult(
            text=answer,
            provider=provider_name,
            model=model_name,
            used_fallback=False,
        )
    except (requests.RequestException, RuntimeError) as exc:
        return LLMGenerationResult(
            text=fallback_text,
            provider=provider_name,
            model=model_name,
            used_fallback=True,
            failure_reason=str(exc),
        )


def _sanitize_model_answer(answer: str) -> str:
    # Limpia etiquetas internas y frases tipicas de "segun el contexto" para
    # mantener una respuesta de usuario final.
    import re

    text = str(answer or "").strip()
    if not text:
        return ""
    text = re.sub(r"\s*\[(?:S|T|A)\d+\]", "", text)
    text = _strip_internal_reference_phrases(text)
    blocked_prefixes = (
        "ruta elegida:",
        "ruta decidida",
        "filtro semantico",
        "filtro semántico",
        "confidence=",
        "tabular_score=",
        "semantic_score=",
        "contexto recuperado:",
        "datos tabulares recuperados:",
        "contexto semantico recuperado:",
        "contexto semántico recuperado:",
        "respuesta provisional:",
    )
    lines = []
    for line in text.splitlines():
        stripped = line.strip()
        normalized = stripped.lower()
        if any(normalized.startswith(prefix) for prefix in blocked_prefixes):
            continue
        lines.append(line.rstrip())
    return "\n".join(lines).strip()


def _strip_internal_reference_phrases(text: str) -> str:
    # Reescribe inicios que revelan el mecanismo RAG sin alterar el contenido academico.
    import re

    cleaned = text.strip()
    patterns = (
        r"^\s*(?:en|segun|según|de acuerdo con|con)\s+el\s+contexto\s+(?:proporcionado|recuperado|disponible)\s*,?\s*",
        r"^\s*(?:en|segun|según|de acuerdo con|con)\s+la\s+informacion\s+(?:proporcionada|recuperada|disponible)\s*,?\s*",
        r"^\s*(?:la\s+)?evidencia\s+(?:proporcionada|recuperada|disponible)\s+(?:indica|dice|muestra)\s+que\s+",
        r"^\s*el\s+contexto\s+(?:proporcionado|recuperado|disponible)\s+(?:indica|dice|muestra)\s+que\s+",
        r"^\s*los\s+datos\s+(?:proporcionados|recuperados|disponibles)\s+(?:indican|dicen|muestran)\s+que\s+",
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


def _validate_model_answer_against_bundle(answer: str, bundle: RetrievalBundle) -> str | None:
    # Punto de validacion central; puede ampliarse con checks de filas faltantes.
    if _contains_internal_reference(answer):
        return "La respuesta del LLM menciono detalles internos del sistema."
    return None


def _contains_internal_reference(answer: str) -> bool:
    normalized = normalize_text(answer)
    forbidden = (
        "contexto proporcionado",
        "contexto recuperado",
        "contexto disponible",
        "informacion proporcionada",
        "informacion recuperada",
        "evidencia recuperada",
        "evidencia proporcionada",
        "bloques recuperados",
        "bloque recuperado",
        "datos recuperados",
        "fragmentos recuperados",
        "segun el contexto",
        "segun la evidencia",
        "segun los datos proporcionados",
    )
    return any(phrase in normalized for phrase in forbidden)


def _invalid_schedule_answer(answer: str, bundle: RetrievalBundle) -> str | None:
    # Protege contra una confusion frecuente: presentar horarios como examenes.
    if not _has_tabular_title(bundle, "Horarios"):
        return None
    answer_norm = normalize_text(answer)
    forbidden = (
        "convocatoria",
        "primera convocatoria",
        "segunda convocatoria",
        "examen",
        "examenes",
    )
    for token in forbidden:
        if token in answer_norm:
            return "La respuesta del LLM presento horarios de clase como examenes o convocatorias."
    return None


def _missing_schedule_rows(answer: str, bundle: RetrievalBundle) -> list[str]:
    # Auditoria opcional de completitud para listados de horarios.
    missing: list[str] = []
    for item in bundle.tabular:
        if "Horarios" not in item.title:
            continue
        for row in item.rows[:_tabular_context_row_limit(item)]:
            if not _answer_mentions_schedule_row(answer, row):
                summary = _schedule_row_summary(row)
                if summary:
                    missing.append(summary)
    return missing


def _answer_mentions_schedule_row(answer: str, row: dict) -> bool:
    day = normalize_text(str(row.get("dia_semana") or ""))
    start = str(row.get("hora_inicio") or "").strip()
    end = str(row.get("hora_fin") or "").strip()
    turn = normalize_text(str(row.get("turno") or ""))
    aula = normalize_text(str(row.get("aula") or ""))
    if not any((day, start, end, turn, aula)):
        return False
    for line in answer.splitlines():
        line_norm = normalize_text(line)
        if day and day not in line_norm:
            continue
        if start and start not in line:
            continue
        if end and end not in line:
            continue
        if turn and turn not in line_norm:
            continue
        if aula and aula not in line_norm:
            continue
        return True
    return False


def _schedule_row_summary(row: dict) -> str:
    subject = str(row.get("asignatura") or "").strip()
    day = str(row.get("dia_semana") or "").strip()
    start = str(row.get("hora_inicio") or "").strip()
    end = str(row.get("hora_fin") or "").strip()
    aula = str(row.get("aula") or "").strip()
    slot = " ".join(part for part in (day, f"{start}-{end}" if start and end else start or end, aula) if part)
    return " ".join(part for part in (subject, slot) if part)


def _missing_exam_rows(answer: str, bundle: RetrievalBundle) -> list[str]:
    # Auditoria opcional de completitud para listados de examenes.
    answer_norm = normalize_text(answer)
    missing: list[str] = []
    for item in bundle.tabular:
        if "Examenes" not in item.title:
            continue
        for row in item.rows[:_tabular_context_row_limit(item)]:
            subject = normalize_text(str(row.get("asignatura") or ""))
            if not subject:
                continue
            if subject not in answer_norm or not _answer_mentions_exam_date(answer, row):
                date = _format_prompt_date(row.get("dia"), row.get("mes")) or "fecha sin indicar"
                missing.append(f"{row.get('asignatura')} {date}")
    return missing


def _answer_mentions_exam_date(answer: str, row: dict) -> bool:
    import re

    day = row.get("dia")
    month = row.get("mes")
    if day in (None, "") and month in (None, ""):
        return True
    if day in (None, "") or month in (None, ""):
        return str(day or month) in answer
    day_text = str(day).lstrip("0") or "0"
    month_text = str(month).lstrip("0") or "0"
    if re.search(rf"\b0?{re.escape(day_text)}\s*/\s*0?{re.escape(month_text)}\b", answer):
        return True
    month_name = _SPANISH_MONTH_NAMES.get(month_text)
    if month_name and re.search(rf"\b0?{re.escape(day_text)}\s+de\s+{month_name}\b", normalize_text(answer)):
        return True
    return False


_SPANISH_MONTH_NAMES = {
    "1": "enero",
    "2": "febrero",
    "3": "marzo",
    "4": "abril",
    "5": "mayo",
    "6": "junio",
    "7": "julio",
    "8": "agosto",
    "9": "septiembre",
    "10": "octubre",
    "11": "noviembre",
    "12": "diciembre",
}


def build_user_prompt(bundle: RetrievalBundle, *, max_context_chars: int = 7000) -> str:
    # El prompt separa instrucciones de ruta, filtros y bloques de contexto
    # para que el modelo no tenga que inferir el origen de cada dato.
    route = bundle.route.route
    filter_notes = _filter_notes(bundle)
    header = [
        f"Pregunta del usuario: {bundle.question}",
        f"Ruta decidida por el sistema: {route}",
        "",
        *_conversation_history_prompt(bundle),
        "",
        "Debes responder usando solo la informacion academica listada abajo.",
        "Si la informacion es parcial, explicalo y evita afirmar mas de lo que sabes.",
        "No resumas todos los bloques: selecciona solo los que realmente ayuden a contestar la pregunta.",
        "Si detectas ambigüedad entre asignaturas, titulaciones o cursos, dilo antes de responder con detalle.",
        "Si hay varias asignaturas con el mismo nombre, empieza diciendo que depende de la titulacion y enumera las diferencias presentes.",
        "En ese caso no empieces la respuesta con una cifra concreta salvo que todos los bloques coincidan exactamente.",
        "Si la pregunta pide un listado tabular, no hagas una muestra: incluye todas las filas recuperadas que respondan a la pregunta.",
        *_tabular_content_guidance(bundle),
        *_semantic_document_guidance(bundle),
        "Si la pregunta pide algo concreto y los datos no contienen ese dato exacto, indicalo con claridad.",
        "La respuesta final debe ser limpia y profesional: no incluyas rutas, filtros, scores, etiquetas [S1]/[T1]/[A1], ni diagnosticos internos.",
        "",
        *filter_notes,
        "",
        *_clarification_prompt_guidance(bundle),
        "",
        "Prioridad segun la ruta:",
        *_route_prompt_guidance(route, bundle),
        "",
        "Informacion academica disponible:",
    ]
    context = build_context_block(bundle, max_chars=max_context_chars)
    footer = [
        "",
        "Instrucciones de salida:",
        "1. Responde en espanol.",
        "2. Empieza por la conclusion mas util para el usuario.",
        "3. Usa solo la informacion necesaria; no copies fragmentos largos.",
        "4. No muestres etiquetas internas como [S1], [T1], [A1], rutas, filtros ni puntuaciones.",
        "5. Si una parte de la pregunta no tiene datos suficientes, responde la parte que si puedas y di exactamente que falta.",
        "6. Si no hay informacion para responder nada, di que no encuentras esa informacion y pide reformular o concretar la pregunta.",
        "7. En listados tabulares, prioriza completitud y legibilidad: agrupa, pero no resumas eliminando filas.",
        "8. No menciones contexto, evidencia, datos recuperados, bloques, fuentes internas ni que estas usando informacion proporcionada.",
        "9. No menciones que eres un modelo ni hables del prompt.",
    ]
    return "\n".join([*header, context, *footer]).strip()


def _conversation_history_prompt(bundle: RetrievalBundle) -> list[str]:
    # Historial corto: sirve para resolver referencias, no para recuperar nuevos datos.
    if not bundle.conversation_history:
        return []
    lines = [
        "Historial reciente de esta sesion:",
        "Usalo solo para resolver referencias, aclaraciones o continuidad de la pregunta actual.",
    ]
    for message in bundle.conversation_history[-6:]:
        role = "Usuario" if message.get("role") == "user" else "Asistente"
        content = " ".join(str(message.get("content") or "").split())
        if content:
            lines.append(f"- {role}: {content[:700]}")
    return lines


def _filter_notes(bundle: RetrievalBundle) -> list[str]:
    # Notas de filtros/perfil: ayudan al LLM a entender por que solo ve cierto corpus.
    notes: list[str] = []
    if bundle.user_profile:
        degree = bundle.user_profile.get("degree")
        degree_year = bundle.user_profile.get("degree_year")
        if degree:
            notes.append(f"Perfil del usuario: titulacion={degree}. Usa esta titulacion como contexto preferente.")
        if degree_year:
            notes.append(
                f"Perfil del usuario: curso del grado={degree_year}. "
                "Prioriza evidencia de ese curso si existe, sin descartar informacion general."
            )
    if bundle.semantic_where:
        notes.append(f"Filtro semantico aplicado: {bundle.semantic_where}")
    for reason in bundle.semantic_filter_reasons:
        notes.append(f"- {reason}")
        if "varias asignaturas" in reason:
            notes.append("- Aviso: hay ambiguedad de asignatura; compara las titulaciones recuperadas antes de concluir.")
    return notes


def _tabular_content_guidance(bundle: RetrievalBundle) -> list[str]:
    # Instrucciones dinamicas cuando el bundle trae tablas; reducen errores de formato.
    lines: list[str] = []
    if _has_tabular_title(bundle, "Examenes"):
        lines.extend(
            [
                "Para listados de examenes, agrupa por convocatoria cuando ayude y conserva asignatura, fecha, hora y aula de cada fila.",
                "En listados de examenes, evita fichas verticales con una linea por campo; usa una linea compacta por examen.",
                "Formato obligatorio para listados de examenes: encabezado de convocatoria y bullets tipo '- Asignatura: 8/1 a las 10:00, aula A1'.",
                "No uses sub-bullets del tipo '- Asignatura:' seguido de otra linea con Convocatoria/fecha/hora/aula.",
                "Antes de responder un listado de examenes, cuenta las filas recuperadas y comprueba que tu respuesta incluye el mismo numero de examenes.",
                "En examenes, usa la fecha exacta de los campos dia/mes o fecha; no infieras el mes desde el nombre de la convocatoria.",
                "Si una convocatoria se llama Febrero pero la fecha es 8/1, escribe convocatoria de febrero y fecha 8/1; no escribas 8 de febrero.",
                "No digas que no hay informacion de una convocatoria si esa convocatoria aparece en el contexto recuperado.",
            ]
        )
    if _has_tabular_title(bundle, "Horarios"):
        lines.extend(
            [
                "El bloque Horarios encontrados contiene horarios de clase, no examenes.",
                "Para horarios, no uses las palabras convocatoria, examen, primera convocatoria ni segunda convocatoria.",
                "Presenta cada clase con dia de la semana, hora de inicio-fin, turno y aula.",
            ]
        )
    return lines


def _semantic_document_guidance(bundle: RetrievalBundle) -> list[str]:
    # Instrucciones dinamicas segun document_type: normativa y plazos requieren
    # conservar cifras, fechas y requisitos con mucha precision.
    document_types = {str(item.metadata.get("document_type") or "guia_docente") for item in bundle.semantic}
    lines: list[str] = []
    if "plazo_interes" in document_types:
        lines.extend(_semantic_deadline_guidance(bundle))
    if "normativa" not in document_types:
        return lines
    question_norm = normalize_text(bundle.question)
    lines.extend(
        [
        "Para normativa, conserva literalmente las cifras, porcentajes, plazos, documentos exigidos, firmas, plataformas y unidades administrativas que respondan a la pregunta.",
        "Si la pregunta pide requisitos o documentacion, no omitas ningun requisito documental que aparezca en los bloques relevantes.",
        ]
    )
    if "junta de centro" in question_norm and (
        "compone" in question_norm or "composicion" in question_norm or "porcentaje" in question_norm
    ):
        lines.append("Para composicion de organos, incluye tanto numero de miembros como porcentaje de cada sector.")
    if "incidencia" in question_norm or "incidencias" in question_norm:
        lines.append("Para examenes de incidencias, distingue supuestos de solicitud, plazo y documentacion; si aparece certificado medico, PDF generado o firma del estudiante, mencionalos.")
        if "enfermedad" in question_norm:
            lines.append("Si el motivo es enfermedad y el procedimiento menciona documento PDF generado por la aplicacion firmado por el estudiante y certificado medico oficial, incluye ambos.")
    if "horario" in question_norm or "examen oficial" in question_norm or "fecha de un examen" in question_norm:
        lines.append("Para cambios de horario o examen oficial, menciona el envio a Secretaria de Direccion si aparece en la normativa.")
    if "practicas" in question_norm and ("empresa" in question_norm or "externas" in question_norm):
        lines.append("Para practicas externas, incluye equivalencia de horas por credito, periodos minimos, calificacion, efecto en nota media y creditos aprobados si aparecen.")
        lines.append("Si aparecen ECTS maximos o 'Hasta 6', incluye ese limite de reconocimiento.")
    return lines


def _semantic_deadline_guidance(bundle: RetrievalBundle) -> list[str]:
    # Guia especifica para plazos, donde tramites parecidos tienen fechas distintas.
    question_norm = normalize_text(bundle.question)
    lines = [
        "Para plazos de interes, conserva literalmente los rangos de fechas, el curso academico, el tipo de estudiante y el tramite que correspondan a la pregunta.",
        "No sustituyas un plazo preguntado por otro plazo cercano: distingue convocatoria ordinaria III, convocatoria extraordinaria para finalizacion del titulo, tribunal de compensacion, cambios de grupo, anulacion y modificacion de matricula.",
    ]
    if "tribunal de compensacion" in question_norm or "compensacion" in question_norm:
        lines.append("Si la pregunta es sobre Tribunal de Compensacion, no respondas con la Convocatoria Extraordinaria para finalizacion del titulo salvo que se pregunte expresamente por ella.")
    if "cambio de grupo" in question_norm or "grupo" in question_norm:
        lines.append("Para cambio de grupo, separa compensacion de grupos, otros motivos, causas tasadas y DLEXT si aparecen.")
    if "homologacion" in question_norm or "extranjero" in question_norm:
        lines.append("Para homologacion de titulo extranjero, diferencia la convocatoria de octubre de la convocatoria de junio.")
    if "anulacion" in question_norm or "anular" in question_norm:
        lines.append("Para anulacion de matricula, distingue devolucion completa, admision en otra titulacion/universidad y resto de estudiantes si aparecen.")
    return lines


def _has_tabular_title(bundle: RetrievalBundle, marker: str) -> bool:
    return any(marker in item.title for item in bundle.tabular)


def _clarification_prompt_guidance(bundle: RetrievalBundle) -> list[str]:
    # Si hay aclaracion, el LLM no debe contestar la pregunta academica todavia.
    if not bundle.clarification:
        return []
    return [
        "Aclaracion obligatoria detectada por el sistema:",
        bundle.clarification.message,
        "No respondas aun a la pregunta academica. Pide al usuario que elija una de estas opciones:",
        *[
            f"- {option.titulacion_nombre} | {option.curso_academico or 'curso no indicado'} | codigo {option.codigo_asignatura}"
            for option in bundle.clarification.options
        ],
    ]


def build_context_block(bundle: RetrievalBundle, *, max_chars: int = 7000) -> str:
    # Serializa tabular+semantico en bloques etiquetados. Las etiquetas ayudan al
    # modelo dentro del prompt, pero el system prompt prohibe mostrarlas al usuario.
    blocks: list[str] = []
    if bundle.clarification:
        blocks.append(_format_clarification_block(bundle.clarification))
    for index, item in enumerate(bundle.tabular, start=1):
        blocks.append(_format_tabular_block(index, item))
    for index, item in enumerate(bundle.semantic, start=1):
        blocks.append(_format_semantic_block(index, item))
    full_text = "\n\n".join(blocks).strip()
    if len(full_text) <= max_chars:
        return full_text
    return full_text[: max(0, max_chars - 20)].rstrip() + "\n[contexto recortado]"


def _format_clarification_block(clarification) -> str:
    # Bloque especial para que el LLM pida eleccion en vez de contestar con datos mezclados.
    lines = ["[A1] Aclaracion necesaria", clarification.message]
    for option in clarification.options:
        lines.append(
            "- "
            + " | ".join(
                part
                for part in (
                    option.nombre_asignatura,
                    option.titulacion_nombre,
                    option.curso_academico or "",
                    f"codigo {option.codigo_asignatura}",
                )
                if part
            )
        )
    return "\n".join(lines)


def _format_tabular_block(index: int, item: RetrievedContext) -> str:
    # Bloque tabular completo para prompt: conserva total de filas para exigir completitud.
    lines = [f"[T{index}] {item.title}"]
    row_limit = _tabular_context_row_limit(item)
    if item.rows:
        lines.append(f"Total de filas recuperadas en este bloque: {len(item.rows)}")
        if "Examenes" in item.title:
            lines.append(f"Debes incluir {min(len(item.rows), row_limit)} examenes en la respuesta final.")
    for row in item.rows[:row_limit]:
        rendered = _format_tabular_row_for_prompt(item.title, row)
        if rendered:
            lines.append(f"- {rendered}")
    if len(item.rows) > row_limit:
        lines.append(f"- [hay {len(item.rows) - row_limit} filas tabulares adicionales no incluidas en el contexto]")
    if len(lines) == 1 and item.text:
        lines.append(f"- {item.text}")
    return "\n".join(lines)


def _format_tabular_row_for_prompt(title: str, row: dict) -> str:
    # Delegacion por tipo de tabla para evitar que el LLM confunda fechas de examen con horarios.
    if "Examenes" in title:
        return _format_exam_row_for_prompt(row)
    if "Horarios" in title:
        return _format_schedule_row_for_prompt(row)
    return ", ".join(f"{key}: {value}" for key, value in row.items() if value not in (None, ""))


def _format_exam_row_for_prompt(row: dict) -> str:
    # Incluye una nota explicita sobre dia/mes porque las convocatorias no siempre
    # coinciden con el mes real del examen.
    parts = []
    for key in ("codigo", "asignatura", "curso", "titulacion", "convocatoria", "tipo_examen"):
        value = row.get(key)
        if value not in (None, ""):
            parts.append(f"{key}: {value}")
    date = _format_prompt_date(row.get("dia"), row.get("mes"))
    if date:
        parts.append(f"fecha: {date}")
        parts.append("nota_fecha: la fecha anterior se forma con dia/mes y no con el nombre de la convocatoria")
    for key in ("hora", "aula", "curso_academico"):
        value = row.get(key)
        if value not in (None, ""):
            parts.append(f"{key}: {value}")
    return ", ".join(parts)


def _format_schedule_row_for_prompt(row: dict) -> str:
    # Marca tipo_dato para impedir que horarios de clase se redacten como examenes.
    parts = ["tipo_dato: horario de clase"]
    for key in (
        "codigo",
        "asignatura",
        "curso",
        "titulacion",
        "cuatrimestre",
        "dia_semana",
        "hora_inicio",
        "hora_fin",
        "turno",
        "aula",
        "curso_academico",
    ):
        value = row.get(key)
        if value not in (None, ""):
            parts.append(f"{key}: {value}")
    return ", ".join(parts)


def _format_prompt_date(day, month) -> str | None:
    if day in (None, "") and month in (None, ""):
        return None
    if day in (None, ""):
        return str(month)
    if month in (None, ""):
        return str(day)
    return f"{day}/{month}"


def _tabular_context_row_limit(item: RetrievedContext) -> int:
    # Algunos listados necesitan mas filas que el limite general para no perder respuesta.
    if item.title in {
        "Asignaturas encontradas",
        "Asignaturas relacionadas",
        "Titulaciones encontradas",
        "Plazos TFE",
    }:
        return DEFAULT_TABULAR_CONTEXT_ROWS
    if item.title in {
        "Dias festivos",
        "Dias no lectivos",
    }:
        return DEFAULT_CALENDAR_CONTEXT_ROWS
    if item.title == "Examenes encontrados":
        return DEFAULT_CALENDAR_CONTEXT_ROWS
    return 12


def _format_semantic_block(index: int, item: RetrievedContext) -> str:
    # Bloque semantico: metadatos utiles arriba y texto del chunk debajo.
    meta = item.metadata
    header_parts = [
        str(meta.get("nombre_asignatura") or item.title),
        str(meta.get("seccion") or "Contenido"),
        str(meta.get("titulacion_nombre") or ""),
    ]
    header = " | ".join(part for part in header_parts if part)
    source_url = str(meta.get("source_url") or "")
    lines = [f"[S{index}] {header}"]
    if source_url:
        lines.append(f"Fuente: {source_url}")
    lines.append("Texto:")
    lines.append(item.text.strip())
    return "\n".join(lines)


def _route_prompt_guidance(route: str, bundle: RetrievalBundle) -> list[str]:
    # Instrucciones de prioridad segun la ruta decidida por router.py.
    if route == "tabular":
        lines = [
            "- Usa primero los bloques [T...] para responder.",
            "- Si hay bloques [S...], usalos solo como apoyo secundario.",
            "- Prioriza fechas, horas, aulas, creditos, codigos y nombres exactos.",
            "- Si el bloque tabular contiene varias filas, responde con todas las filas relevantes.",
        ]
        if _has_tabular_title(bundle, "Examenes"):
            lines.extend(
                [
                    "- En examenes, una forma recomendable es agrupar por convocatoria y listar asignatura, fecha, hora y aula.",
                    "- En listados de examenes, usa bullets compactos de una linea por asignatura; evita repetir Convocatoria/Fecha/Hora/Aula como campos separados.",
                    "- Formato recomendado: 'Convocatoria de febrero - Primera convocatoria:' y debajo '- Matematicas I: 16/1 a las 10:00, aula IM2.1'.",
                    "- Si el bloque dice que hay 10 filas de examenes, la respuesta debe contener 10 bullets de examenes.",
                    "- En examenes, respeta la fecha exacta de cada fila; la convocatoria no sustituye al campo mes.",
                ]
            )
        if _has_tabular_title(bundle, "Horarios"):
            lines.extend(
                [
                    "- En horarios de clase, agrupa por dia o turno si mejora la lectura.",
                    "- No uses encabezados de convocatoria para horarios.",
                    "- Formato recomendado: '- Lunes: 16:00-17:30, Turno 2, aula IMP212-AULA IM.2.8'.",
                ]
            )
        return lines
    if route == "semantic":
        return [
            "- Usa primero los bloques [S...] para responder.",
            "- No conviertas un fragmento parcial en una conclusion demasiado amplia.",
            "- Prioriza evaluacion, contenidos, competencias, metodologia o bibliografia segun la pregunta.",
        ]
    return [
        "- Combina bloques [T...] y [S...] solo si ambos aportan informacion util.",
        "- Distingue claramente que dato sale de la parte tabular y cual del contenido de la guia.",
        "- Si una de las dos fuentes no aporta nada claro, dilo y apóyate en la otra.",
    ]

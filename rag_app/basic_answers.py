from __future__ import annotations

# Respuestas directas para preguntas de cortesia, alcance o uso del asistente.
# Evitan consultar MySQL/Chroma cuando la pregunta no necesita datos academicos.
# chat_service.py las evalua antes de routing/retrieval para responder rapido y
# no contaminar la recuperacion con saludos o preguntas sobre el propio sistema.

from dataclasses import dataclass
import re

from rag_app.text_utils import normalize_text, tokenize


@dataclass(slots=True, frozen=True)
class BasicAnswer:
    # intent se conserva en el RetrievalBundle sintetico para trazabilidad CLI/debug.
    intent: str
    text: str


def answer_basic_question(question: str) -> BasicAnswer | None:
    # Estas intenciones tienen prioridad sobre el routing academico.
    normalized = normalize_text(question).strip(" ?.!,:;")
    tokens = set(tokenize(question))
    if not normalized:
        return None

    if _is_greeting(normalized, tokens):
        return BasicAnswer(
            intent="greeting",
            text=(
                "Hola. Soy el asistente académico de la ETSI de la Universidad de Huelva. "
                "Puedes preguntarme por horarios, aulas, exámenes, asignaturas, titulaciones, calendario académico "
                "y datos de guías docentes disponibles en la base cargada."
            ),
        )
    if _is_assistant_identity(normalized, tokens):
        return BasicAnswer(
            intent="assistant_identity",
            text=(
                "Soy un asistente académico para consultar información de la ETSI de la Universidad de Huelva. "
                "Trabajo con la información académica cargada en esta aplicación y te ayudo a encontrar datos "
                "sobre asignaturas, horarios, aulas, exámenes, titulaciones, calendario académico y guías docentes."
            ),
        )
    if _is_scope_question(normalized, tokens):
        return BasicAnswer(
            intent="assistant_scope",
            text=(
                "Puedo responder preguntas sobre horarios, aulas, exámenes, asignaturas, titulaciones, calendario académico "
                "y contenidos de guías docentes, como evaluación, prácticas, competencias, bibliografía, contenidos, "
                "metodología o recomendaciones. Si una asignatura aparece en varias titulaciones, te pediré que elijas una "
                "para poder responder con precisión."
            ),
        )
    if _is_degree_capability_question(normalized, tokens):
        return BasicAnswer(
            intent="degree_capability",
            text=(
                "Puedes consultarme por las titulaciones disponibles en la base academica cargada de la ETSI, "
                "incluyendo grados, dobles grados y titulaciones relacionadas con un ambito concreto cuando esos datos "
                "esten disponibles. Para obtener el listado exacto, pregunta: que titulaciones hay en la etsi."
            ),
        )
    if _is_usage_question(normalized, tokens):
        return BasicAnswer(
            intent="usage_help",
            text=(
                "Puedes escribir preguntas en lenguaje natural. Por ejemplo: "
                "“¿en qué aula se da Matemáticas I?”, “¿cuándo es el examen de Física I?”, "
                "“¿cómo se evalúa Robótica?” o “Listame las titulaciones que existen en la ETSI”. "
                "Cuanto mas concreta sea la asignatura, titulacion, curso academico, convocatoria, cuatrimestre "
                "o aspecto que necesitas, mejor podre ayudarte."
            ),
        )
    if _is_etsi_question(normalized, tokens):
        return BasicAnswer(
            intent="etsi_basic",
            text=(
                "La ETSI es la Escuela Técnica Superior de Ingeniería de la Universidad de Huelva. "
                "En este chat puedo ayudarte a consultar información académica relacionada con sus titulaciones, "
                "asignaturas, horarios, exámenes, calendario y guías docentes, siempre que esa información esté "
                "disponible en la base cargada."
            ),
        )
    if _is_data_limit_question(normalized, tokens):
        return BasicAnswer(
            intent="data_limits",
            text=(
                "Respondo solo con la información disponible en la base cargada. Si no encuentro un dato, te lo diré "
                "claramente. En ese caso puedes reformular la pregunta, indicar la titulación, añadir el código de la "
                "asignatura o concretar el curso académico."
            ),
        )
    if _is_ambiguity_question(normalized, tokens):
        return BasicAnswer(
            intent="ambiguity_help",
            text=(
                "Te pido elegir una titulación cuando una misma asignatura aparece en varias titulaciones o códigos. "
                "Esa elección evita mezclar horarios, exámenes o criterios de evaluación de guías distintas."
            ),
        )
    if _is_source_question(normalized, tokens):
        return BasicAnswer(
            intent="source_help",
            text=(
                "Uso la base académica cargada en la aplicación: datos estructurados de titulaciones, asignaturas, horarios, "
                "aulas, exámenes y calendario, junto con fragmentos de guías docentes indexadas. No consulto información "
                "externa en tiempo real desde el chat. Aunque contengo un sistema que actualiza mi información periodicamente."
            ),
        )
    return None


def _is_greeting(normalized: str, tokens: set[str]) -> bool:
    # Saludos cortos: si vienen mezclados con contenido academico, se deja pasar al RAG.
    return normalized in {"hola", "buenas", "buenos dias", "buenas tardes", "buenas noches"} or (
        tokens & {"hola", "buenas"} and len(tokens) <= 3
    )


def _is_assistant_identity(normalized: str, tokens: set[str]) -> bool:
    # Preguntas sobre identidad/capacidad del asistente, no sobre datos ETSIA.
    if "quien eres" in normalized or "que eres" in normalized or "quien eres tu" in normalized:
        return True
    return bool({"asistente", "chatbot"} & tokens and {"eres", "sirves"} & tokens)


def _is_scope_question(normalized: str, tokens: set[str]) -> bool:
    # Explica el alcance funcional sin llamar a la base de datos.
    scope_phrases = (
        "que puedes responder",
        "a que puedes responder",
        "que tipo de informacion",
        "que informacion puedes",
        "sobre que puedes",
        "que te puedo preguntar",
        "que puedo preguntarte",
    )
    return any(phrase in normalized for phrase in scope_phrases) or (
        {"puedes", "responder"} <= tokens and {"informacion", "preguntas", "preguntar"} & tokens
    )


def _is_usage_question(normalized: str, tokens: set[str]) -> bool:
    # Ayuda de uso y ejemplos de preguntas.
    usage_phrases = (
        "como te uso",
        "como puedo usar",
        "como se usa",
        "como funciona",
        "como debo preguntar",
        "como tengo que preguntar",
        "respuesta precisa",
        "puedes ayudarme",
        "ayuda",
        "ejemplos de preguntas",
    )
    return any(phrase in normalized for phrase in usage_phrases) or normalized in {"ayudame", "necesito ayuda"}


def _is_degree_capability_question(normalized: str, tokens: set[str]) -> bool:
    # Preguntas sobre si el asistente puede consultar titulaciones, no el listado real.
    if "relacionad" in normalized or tokens & {"minas", "minera", "informatica", "mecanica", "forestal", "agricola", "electrica", "quimica"}:
        return False
    return bool(tokens & {"titulacion", "titulaciones", "grado", "grados"}) and (
        "puedo consultar" in normalized
        or "puedes consultar" in normalized
        or "puedo preguntarte" in normalized
    )


def _is_etsi_question(normalized: str, tokens: set[str]) -> bool:
    # Solo responde definiciones basicas de ETSI; preguntas academicas concretas
    # con "ETSI" siguen el flujo normal.
    if "etsi" not in tokens:
        return False
    if re.search(r"\bque es\b", normalized):
        return True
    if any(phrase in normalized for phrase in ("que significa", "que quiere decir", "donde esta")):
        return True
    return tokens <= {"etsi", "la"}


def _is_data_limit_question(normalized: str, tokens: set[str]) -> bool:
    # Gestiona expectativas sobre datos disponibles y ausencia de internet en runtime.
    limit_phrases = (
        "por que no encuentras",
        "no encuentras informacion",
        "no tienes informacion",
        "no tienes datos",
        "que pasa si no sabes",
        "que haces si no sabes",
    )
    return any(phrase in normalized for phrase in limit_phrases) or (
        {"datos", "informacion"} & tokens and {"tienes", "cargada", "disponible"} & tokens and "que" in tokens
    )


def _is_ambiguity_question(normalized: str, tokens: set[str]) -> bool:
    # Explica por que el sistema pide elegir titulacion ante asignaturas repetidas.
    ambiguity_phrases = (
        "por que me pides titulacion",
        "por que necesitas titulacion",
        "por que tengo que elegir",
        "por que me pides elegir",
        "por que hay que elegir",
    )
    return any(phrase in normalized for phrase in ambiguity_phrases) or (
        {"titulacion", "elegir"} <= tokens and {"por", "porque"} & tokens
    )


def _is_source_question(normalized: str, tokens: set[str]) -> bool:
    # Respuesta transparente sobre origen de datos sin revelar detalles internos.
    source_phrases = (
        "de donde sacas",
        "cual es tu fuente",
        "que fuentes usas",
        "de donde sale",
        "usas internet",
        "consultas internet",
    )
    return any(phrase in normalized for phrase in source_phrases) or (
        {"fuente", "fuentes"} & tokens and {"usas", "utilizas", "tienes"} & tokens
    )

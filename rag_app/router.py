from __future__ import annotations

# Clasificador heuristico de preguntas entre datos tabulares, documentos semanticos
# o consultas hibridas que necesitan ambas fuentes.
# Su decision condiciona RetrievalLayer: ruta tabular consulta MySQL, ruta
# semantica consulta ChromaDB y ruta hibrida combina ambos contextos.

from dataclasses import dataclass
from typing import Literal

from rag_app.text_utils import normalize_text, tokenize


RouteKind = Literal["tabular", "semantic", "hybrid"]


TABULAR_KEYWORDS = {
    "examen",
    "examenes",
    "aula",
    "aulas",
    "horario",
    "horarios",
    "clase",
    "clases",
    "credito",
    "creditos",
    "cuatrimestre",
    "fecha",
    "dia",
    "dias",
    "hora",
    "horas",
    "calendario",
    "cierre",
    "actas",
    "cuantas",
    "cuantos",
    "numero",
    "total",
    "asignatura",
    "asignaturas",
    "titulacion",
    "titulaciones",
    "itinerario",
    "itinerarios",
    "grado",
    "grados",
    "curso",
    "cursos",
    "primero",
    "segundo",
    "tercero",
    "cuarto",
    "quinto",
}

SEMANTIC_KEYWORDS = {
    "evaluacion",
    "evalua",
    "evalua",
    "evaluar",
    "continua",
    "bibliografia",
    "competencias",
    "objetivos",
    "objetivo",
    "metodologia",
    "contenidos",
    "contenido",
    "temario",
    "requisitos",
    "recomendaciones",
    "profesorado",
    "descripcion",
    "guia",
    "criterios",
    "criterio",
    "nota",
    "notas",
    "minima",
    "minimo",
    "peso",
    "pesos",
    "porcentaje",
    "porcentajes",
    "ponderacion",
    "practicas",
    "practica",
    "aprobar",
    "aprueba",
    "apruebo",
    "media",
    "calificacion",
    "calificaciones",
    "normativa",
    "reglamento",
    "procedimiento",
    "matricula",
    "reconocimiento",
    "b1",
    "acreditacion",
    "externas",
    "tfg",
    "tfm",
    "compensacion",
    "junta",
    "organos",
    "gobierno",
    "coordinacion",
    "coordinador",
    "coordinadores",
    "incidencias",
    "incidencia",
    "ordinaria",
    "ordinarias",
    "desfavorable",
    "plazo",
    "plazos",
    "solicitud",
    "entrega",
}

HYBRID_MARKERS = {
    "informacion",
    "info",
    "datos",
    "resumen",
    "todo",
    "general",
}

TABULAR_LISTING_MARKERS = {
    "lista",
    "listar",
    "muestra",
    "muestrame",
    "dime",
    "cuales",
    "cual",
    "cuantas",
    "cuantos",
    "veo",
    "aparecen",
}

SEMANTIC_EVALUATION_PHRASES = (
    "como se evalua",
    "como se evalua ",
    "como se evalua la asignatura",
    "sistema de evaluacion",
    "evaluacion continua",
    "evaluacion unica final",
    "nota minima",
    "nota minima hace falta",
    "que nota minima",
    "nota necesaria",
    "hace falta sacar",
    "peso tienen las practicas",
    "que peso tiene",
    "que peso tienen",
    "que porcentaje",
    "hacer media",
    "para hacer media",
    "como aprobar",
    "para aprobar",
    "criterios de evaluacion",
    "como se califica",
    "como se puntua",
    "ponderacion",
)

TABULAR_EVENT_PHRASES = (
    "cuando es el examen",
    "a que hora es el examen",
    "a que hora empieza",
    "en que aula",
    "que horario",
    "que horarios",
    "en que dias",
    "cuando es la primera convocatoria",
    "cuando es la segunda convocatoria",
    "que examenes hay",
    "que fecha",
    "lista las fechas de examenes",
    "lista los examenes",
    "listame las fechas de examenes",
    "listame los examenes",
)

GUIDE_PRIORITY_PHRASES = (
    "que dice la guia",
    "como se evalua",
    "como evalua",
    "que competencias",
    "competencias tiene",
    "que recomienda",
    "resume contenidos",
    "resume el contenido",
    "resume los contenidos",
    "resume el temario",
    "que contenidos",
    "que practicas hay",
    "practicas hay",
    "uso de moviles",
    "convocatoria ii",
    "convocatoria 2",
)

EXPLICIT_TABULAR_DETAIL_PHRASES = (
    "cuando es",
    "cuando se",
    "a que hora",
    "en que aula",
    "que aula",
    "que horario",
    "que horarios",
    "lista las fechas",
    "listame las fechas",
    "lista los examenes",
    "listame los examenes",
)


@dataclass(slots=True, frozen=True)
class RouteDecision:
    # Se guarda dentro de RetrievalBundle para explicar la ruta en CLI/evaluaciones
    # y para que answering.py/llm.py adapten el estilo de respuesta.
    route: RouteKind
    confidence: float
    reasons: list[str]
    tabular_score: int
    semantic_score: int


def route_question(question: str) -> RouteDecision:
    # Clasificador principal. Es heuristico a proposito: rapido, explicable y
    # ajustable con reglas academicas concretas del dominio ETSIA.
    normalized = normalize_text(question)
    tokens = set(tokenize(question))
    tabular_score = _tabular_score(normalized, tokens)
    semantic_score = _semantic_score(normalized, tokens)
    reasons: list[str] = []

    # Normativa y plazos viven en el corpus semantico aunque contengan fechas.
    if is_deadline_query(question):
        # Aunque muchas preguntas de plazos mencionan fechas, estas fechas viven
        # en documentos semanticos de plazos, no en el calendario tabular.
        reasons.append("La pregunta pide plazos de interes.")
        return RouteDecision(
            route="semantic",
            confidence=max(0.82, _confidence(tabular_score, semantic_score, hybrid=False)),
            reasons=reasons,
            tabular_score=tabular_score,
            semantic_score=max(semantic_score, tabular_score + 1),
        )

    if is_document_policy_query(question):
        # Normativa/procedimientos se buscan en documentos, no en tablas de horarios/examenes.
        reasons.append("La pregunta pide normativa o procedimiento documental.")
        return RouteDecision(
            route="semantic",
            confidence=max(0.82, _confidence(tabular_score, semantic_score, hybrid=False)),
            reasons=reasons,
            tabular_score=tabular_score,
            semantic_score=max(semantic_score, tabular_score + 1),
        )

    if (
        _looks_guide_content_query(normalized, tokens)
        and not asks_explicit_tabular_detail(normalized, tokens)
        and not _looks_broad_hybrid_request(tokens)
    ):
        # Preguntas sobre guia no deben degradarse a horarios/examenes solo
        # por mencionar asignatura, convocatoria o evaluacion.
        reasons.append("La pregunta prioriza contenido de la guia docente.")
        return RouteDecision(
            route="semantic",
            confidence=max(0.82, _confidence(tabular_score, semantic_score, hybrid=False)),
            reasons=reasons,
            tabular_score=tabular_score,
            semantic_score=semantic_score,
        )

    if _looks_tabular_event_query(normalized) and _looks_semantic_evaluation_query(normalized, tokens):
        reasons.append("La pregunta combina un dato tabular de horario/examen con evaluacion de la guia docente.")
        return RouteDecision(
            route="hybrid",
            confidence=_confidence(tabular_score, semantic_score, hybrid=True),
            reasons=reasons,
            tabular_score=tabular_score,
            semantic_score=semantic_score,
        )

    if _looks_semantic_evaluation_query(normalized, tokens) and not _looks_broad_hybrid_request(tokens):
        reasons.append("La pregunta pide criterios de evaluacion o calificacion de la guia docente.")
        return RouteDecision(
            route="semantic",
            confidence=max(0.8, _confidence(tabular_score, semantic_score, hybrid=False)),
            reasons=reasons,
            tabular_score=tabular_score,
            semantic_score=semantic_score,
        )

    if _looks_tabular_listing_query(normalized, tokens):
        reasons.append("La pregunta pide un listado o conteo de entidades tabulares.")
        return RouteDecision(
            route="tabular",
            confidence=max(0.72, _confidence(tabular_score, semantic_score, hybrid=False)),
            reasons=reasons,
            tabular_score=tabular_score,
            semantic_score=semantic_score,
        )

    if _looks_hybrid(normalized, tokens, tabular_score, semantic_score):
        if tabular_score:
            reasons.append("La pregunta contiene senales tabulares.")
        if semantic_score:
            reasons.append("La pregunta contiene senales semanticas.")
        if any(marker in tokens for marker in HYBRID_MARKERS):
            reasons.append("La pregunta pide informacion amplia o resumen.")
        return RouteDecision(
            route="hybrid",
            confidence=_confidence(tabular_score, semantic_score, hybrid=True),
            reasons=reasons or ["La pregunta parece requerir varias fuentes."],
            tabular_score=tabular_score,
            semantic_score=semantic_score,
        )

    if semantic_score > tabular_score:
        reasons.append("Predominan terminos propios del contenido de las guias.")
        return RouteDecision(
            route="semantic",
            confidence=_confidence(tabular_score, semantic_score, hybrid=False),
            reasons=reasons,
            tabular_score=tabular_score,
            semantic_score=semantic_score,
        )

    if tabular_score > semantic_score:
        reasons.append("Predominan terminos de horarios, examenes, calendario, entidades o conteos.")
        return RouteDecision(
            route="tabular",
            confidence=_confidence(tabular_score, semantic_score, hybrid=False),
            reasons=reasons,
            tabular_score=tabular_score,
            semantic_score=semantic_score,
        )

    if _mentions_specific_guide_content(normalized):
        reasons.append("La pregunta parece referirse al contenido de una guia concreta.")
        return RouteDecision(
            route="semantic",
            confidence=0.55,
            reasons=reasons,
            tabular_score=tabular_score,
            semantic_score=semantic_score,
        )

    reasons.append("No hay una senal fuerte; se prioriza ruta hibrida por seguridad.")
    return RouteDecision(
        route="hybrid",
        confidence=0.5,
        reasons=reasons,
        tabular_score=tabular_score,
        semantic_score=semantic_score,
    )


def _looks_hybrid(normalized: str, tokens: set[str], tabular_score: int, semantic_score: int) -> bool:
    # Evita convertir en hibridas preguntas que claramente son de guia, porque
    # meter horarios/examenes puede contaminar la respuesta del LLM.
    if (
        _looks_guide_content_query(normalized, tokens)
        and not asks_explicit_tabular_detail(normalized, tokens)
        and not _looks_broad_hybrid_request(tokens)
    ):
        return False
    if _looks_semantic_evaluation_query(normalized, tokens) and not _looks_broad_hybrid_request(tokens):
        return False
    if _looks_tabular_event_query(normalized):
        return False
    if tabular_score > 0 and semantic_score > 0:
        return True
    if any(marker in tokens for marker in HYBRID_MARKERS) and (
        "asignatura" in tokens or "robotica" in tokens or "guia" in tokens
    ):
        return True
    return False


def is_guide_content_query(question: str) -> bool:
    # Helper publico usado por retrieval.py para suprimir resultados tabulares
    # cuando la pregunta pide contenido de guia.
    normalized = normalize_text(question)
    tokens = set(tokenize(question))
    return _looks_guide_content_query(normalized, tokens)


def is_document_policy_query(question: str) -> bool:
    # Helper publico usado por query_filters.py para filtrar document_type=normativa.
    normalized = normalize_text(question)
    tokens = set(tokenize(question))
    policy_tokens = {
        "normativa",
        "reglamento",
        "procedimiento",
        "matricula",
        "reconocimiento",
        "b1",
        "acreditacion",
        "compensacion",
        "tfg",
        "tfm",
        "regimen",
        "junta",
        "organos",
        "coordinacion",
        "incidencias",
        "incidencia",
        "desfavorable",
    }
    if tokens & policy_tokens:
        return True
    if _looks_institutional_policy_query(normalized, tokens):
        return True
    return any(
        phrase in normalized
        for phrase in (
            "practicas externas",
            "practicas en empresas",
            "trabajo fin de grado",
            "trabajo fin de master",
            "regimen interno",
            "año de gracia",
            "ano de gracia",
            "tribunal de compensacion",
        )
    )


def _looks_institutional_policy_query(normalized: str, tokens: set[str]) -> bool:
    # Reglas finas para separar normativa institucional de datos tabulares con palabras similares.
    policy_phrases = (
        "organos de gobierno",
        "junta de centro",
        "ausencia reiterada",
        "regimen interno",
        "coordinacion docente",
        "coordinador docente",
        "coordinador de titulacion",
        "coordinador de curso",
        "equipo docente",
        "coordinador de asignatura",
        "comisiones para la garantia de la calidad",
        "garantia de la calidad",
        "evaluacion unica final",
        "evaluacion continua",
        "examen de incidencias",
        "examenes de incidencias",
        "convocatorias ordinarias",
        "convocatoria ordinaria",
        "examen oficial",
        "fecha de un examen",
        "horario de clase",
        "plataforma guiame",
        "guia docente",
        "guias docentes",
    )
    if any(phrase in normalized for phrase in policy_phrases):
        if "guia docente" not in normalized and "guias docentes" not in normalized:
            if "evaluacion continua" in normalized and "evaluacion unica final" not in normalized:
                return "70" in normalized or "porcentaje" in tokens
            return True
        guide_policy_terms = {
            "formato",
            "entregar",
            "entregarse",
            "plataforma",
            "guiame",
            "comisiones",
            "calidad",
            "informacion",
            "minima",
            "contener",
            "contiene",
            "convocatorias",
            "evaluacion",
        }
        return bool(tokens & guide_policy_terms)

    if {"modificar", "modifica", "cambiar", "cambio"} & tokens and (
        {"horario", "horarios"} & tokens or {"examen", "examenes"} & tokens
    ):
        return True
    if {"practicas", "empresas"} <= tokens:
        return True
    if {"miembro", "junta", "centro"} <= tokens:
        return True
    return False


def is_deadline_query(question: str) -> bool:
    # Helper publico usado por query_filters.py para filtrar document_type=plazo_interes.
    normalized = normalize_text(question)
    tokens = set(tokenize(question))
    if tokens & {"plazo", "plazos"}:
        return True
    deadline_subjects = {
        "anulacion",
        "matricula",
        "matricular",
        "modificacion",
        "grupo",
        "dlext",
        "traslado",
        "traslados",
        "homologacion",
        "idiomas",
        "b1",
        "tribunal",
        "compensacion",
        "ordinaria",
        "extraordinaria",
        "incidencia",
        "incidencias",
        "gracia",
        "doble",
        "practicas",
        "reconocimiento",
        "movilidad",
        "adaptacion",
        "ampliacion",
        "tfg",
        "tfm",
    }
    deadline_actions = {
        "cuando",
        "solicita",
        "solicitar",
        "solicitarse",
        "pedir",
        "pide",
        "hasta",
        "antelacion",
        "resuelve",
        "resolucion",
        "formalizar",
        "formaliza",
        "aportar",
        "existen",
        "diferencia",
    }
    if (tokens & deadline_subjects) and (tokens & deadline_actions):
        return True
    if any(
        phrase in normalized
        for phrase in (
            "cambio de grupo",
            "convocatoria ordinaria iii",
            "convocatoria extraordinaria para finalizacion",
            "tribunal de compensacion",
            "matricula extraordinaria",
            "ano de gracia",
            "año de gracia",
            "anular matricula",
            "anulacion de matricula",
            "traslados entrantes",
            "traslados salientes",
            "acreditacion del nivel b1",
            "acreditacion nivel de idiomas",
            "homologacion de titulo extranjero",
            "estudiantes de movilidad",
            "trabajo fin de grado",
            "trabajo fin de master",
            "trabajo fin grado",
            "trabajo fin master",
            "ampliacion de matricula",
            "adaptacion de titulaciones",
            "adaptacion de grados",
            "cambio de modalidad",
            "modificacion de matricula",
        )
    ):
        return True
    return any(
        phrase in normalized
        for phrase in (
            "fecha limite",
            "fechas limite",
            "plazos de interes",
            "periodo de solicitud",
            "periodo de resolucion",
            "curso academico",
        )
    ) and bool(tokens & {"solicitud", "entrega", "matricula", "convocatoria", "fecha", "fechas"})


def _looks_guide_content_query(normalized: str, tokens: set[str]) -> bool:
    # Contenido de guia: evaluacion, bibliografia, competencias, contenidos, metodologia.
    if any(phrase in normalized for phrase in GUIDE_PRIORITY_PHRASES):
        return True
    if "guia" in tokens:
        return True
    if _looks_semantic_evaluation_query(normalized, tokens):
        return True
    if {"competencias", "bibliografia", "metodologia", "objetivos", "contenidos", "temario"} & tokens:
        return True
    if "practicas" in tokens and not asks_explicit_tabular_detail(normalized, tokens):
        return True
    return False


def asks_explicit_tabular_detail(question: str, tokens: set[str] | None = None) -> bool:
    # Permite que una pregunta sobre una asignatura vaya a tablas si pide aula,
    # horario, fecha o listado concreto.
    normalized = normalize_text(question)
    tokens = tokens or set(tokenize(question))
    if any(phrase in normalized for phrase in EXPLICIT_TABULAR_DETAIL_PHRASES):
        return True
    if {"aula", "aulas", "horario", "horarios", "hora", "horas", "fecha", "fechas"} & tokens:
        return True
    if _looks_tabular_event_query(normalized):
        return True
    if _looks_tabular_listing_query(normalized, tokens):
        return True
    return False


def _mentions_specific_guide_content(normalized: str) -> bool:
    return any(
        marker in normalized
        for marker in (
            "guia",
            "guia docente",
            "bibliografia",
            "evaluacion",
            "competencias",
            "temario",
            "metodologia",
            "recomendaciones",
            "objetivos",
        )
    )


def _looks_tabular_listing_query(normalized: str, tokens: set[str]) -> bool:
    # Listados y conteos son mejor respondidos desde MySQL porque requieren filas completas.
    entity_terms = {
        "asignatura",
        "asignaturas",
        "titulacion",
        "titulaciones",
        "itinerario",
        "itinerarios",
        "examen",
        "examenes",
        "convocatoria",
        "convocatorias",
        "fecha",
        "fechas",
        "dia",
        "dias",
        "festivo",
        "festivos",
    }
    if not any(term in tokens for term in entity_terms):
        return False
    if _looks_semantic_evaluation_query(normalized, tokens):
        return False
    if any(marker in tokens for marker in TABULAR_LISTING_MARKERS):
        return True
    if "que " in normalized and " tiene " in normalized:
        return True
    if "hay" in normalized:
        return True
    return False


def _looks_semantic_evaluation_query(normalized: str, tokens: set[str]) -> bool:
    # Evaluacion academica suele estar en guia docente, aunque la pregunta diga "examen".
    if any(phrase in normalized for phrase in SEMANTIC_EVALUATION_PHRASES):
        return True
    if "evaluacion" in tokens and not _looks_tabular_event_query(normalized):
        return True
    if "nota" in tokens and ("minima" in tokens or "minimo" in tokens or "media" in tokens):
        return True
    if "peso" in tokens or "ponderacion" in tokens or "porcentaje" in tokens:
        return True
    if "aprobar" in tokens or "aprueba" in tokens or "apruebo" in tokens:
        return True
    if "practicas" in tokens and ("peso" in tokens or "nota" in tokens or "evaluacion" in tokens):
        return True
    if "convocatoria" in tokens or "convocatorias" in tokens:
        if any(
            word in tokens
            for word in (
                "evaluacion",
                "continua",
                "unica",
                "criterios",
                "nota",
                "minima",
                "media",
                "aprobar",
                "calificacion",
            )
        ):
            return True
    return False


def _looks_tabular_event_query(normalized: str) -> bool:
    return any(phrase in normalized for phrase in TABULAR_EVENT_PHRASES)


def _looks_broad_hybrid_request(tokens: set[str]) -> bool:
    return any(marker in tokens for marker in HYBRID_MARKERS)


def _tabular_score(normalized: str, tokens: set[str]) -> int:
    # Score explicable: suma senales y boosts por patrones de listado/evento.
    score = sum(1 for token in tokens if token in TABULAR_KEYWORDS)
    if _looks_tabular_listing_query(normalized, tokens):
        score += 2
    if _looks_tabular_event_query(normalized):
        score += 2
    if any(phrase in normalized for phrase in ("curso academico", "primer cuatrimestre", "segundo cuatrimestre")):
        score += 1
    return score


def _semantic_score(normalized: str, tokens: set[str]) -> int:
    # Score de contenido documental; se refuerzan normativa y evaluacion para
    # que no pierdan contra palabras tabulares como "fecha" o "examen".
    score = sum(1 for token in tokens if token in SEMANTIC_KEYWORDS)
    if _looks_institutional_policy_query(normalized, tokens):
        score += 5
    if _looks_semantic_evaluation_query(normalized, tokens):
        score += 3
    if _looks_guide_content_query(normalized, tokens):
        score += 2
    if any(
        phrase in normalized
        for phrase in (
            "que dice la guia",
            "resume el temario",
            "resume contenidos",
            "resume el contenido",
            "que bibliografia",
            "que competencias",
            "que recomienda la guia",
            "antes de cursarla",
        )
    ):
        score += 2
    return score


def _confidence(tabular_score: int, semantic_score: int, *, hybrid: bool) -> float:
    # Confianza aproximada para diagnostico, no para bloquear respuestas.
    total = tabular_score + semantic_score
    if hybrid:
        return 0.65 if total >= 2 else 0.55
    if total <= 0:
        return 0.5
    dominant = max(tabular_score, semantic_score)
    return min(0.95, 0.55 + (dominant / max(total, 1)) * 0.35)

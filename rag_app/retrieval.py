from __future__ import annotations

# Capa de recuperacion comun para RAG: decide ruta y convierte resultados
# tabulares/semanticos en contexto uniforme para respuestas y LLM.
# Es el punto donde router.py, tabular.py y semantic.py se juntan: devuelve
# RetrievalBundle, que despues consumen answering.py, llm.py y chat_service.py.

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from rag_app.clarification import ClarificationRequest
from rag_app.config import DEFAULT_CHROMA_COLLECTION, DEFAULT_CHROMA_PERSIST_DIR
from rag_app.embeddings import EmbeddingSpec, default_embedding_spec
from rag_app.router import RouteDecision, asks_explicit_tabular_detail, is_guide_content_query, route_question
from rag_app.semantic import ChromaSemanticRetriever, SemanticResult
from rag_app.tabular import TabularResult, TabularRetriever
from rag_app.text_utils import tokenize


RetrievedSource = Literal["tabular", "semantic"]


@dataclass(slots=True, frozen=True)
class RetrievedContext:
    # Formato comun de contexto. Las tablas usan rows; los chunks semanticos usan text+metadata.
    source: RetrievedSource
    score: float
    title: str
    text: str
    metadata: dict[str, Any]
    rows: list[dict[str, Any]]


@dataclass(slots=True, frozen=True)
class RetrievalBundle:
    # Paquete completo de recuperacion: incluye pregunta, decision de ruta,
    # filtros aplicados, resultados y estado de aclaracion/perfil.
    question: str
    route: RouteDecision
    semantic_where: dict[str, Any] | None
    semantic_filter_reasons: list[str]
    tabular: list[RetrievedContext]
    semantic: list[RetrievedContext]
    clarification: ClarificationRequest | None = None
    user_profile: dict[str, str] | None = None
    conversation_history: tuple[dict[str, str], ...] = ()

    @property
    def all_items(self) -> list[RetrievedContext]:
        return [*self.tabular, *self.semantic]

    @property
    def has_results(self) -> bool:
        return bool(self.tabular or self.semantic or self.clarification)


def row_to_dict(row: Any) -> dict[str, Any]:
    # Convierte filas de PyMySQL/sqlite Row a dict serializable.
    if isinstance(row, dict):
        return dict(row)
    return dict(row)


def tabular_result_to_contexts(results: list[TabularResult]) -> list[RetrievedContext]:
    # Adapta bloques tabulares a contexto uniforme. El texto es solo preview;
    # rows conserva las filas completas para answering.py y llm.py.
    contexts: list[RetrievedContext] = []
    total = max(len(results), 1)
    for index, result in enumerate(results):
        rows = [row_to_dict(row) for row in result.rows]
        preview = "; ".join(_format_row(row) for row in rows[:3])
        score = max(0.0, 1.0 - (index / total))
        contexts.append(
            RetrievedContext(
                source="tabular",
                score=score,
                title=result.title,
                text=preview,
                metadata={"row_count": len(rows), "result_index": index},
                rows=rows,
            )
        )
    return contexts


def semantic_result_to_contexts(results: list[SemanticResult]) -> list[RetrievedContext]:
    # Chunks Chroma ya traen score/text/metadata; aqui solo se normaliza el titulo.
    contexts: list[RetrievedContext] = []
    for result in results:
        contexts.append(
            RetrievedContext(
                source="semantic",
                score=result.score,
                title=_semantic_title(result),
                text=result.text,
                metadata=dict(result.metadata),
                rows=[],
            )
        )
    return contexts


class RetrievalLayer:
    def __init__(
        self,
        *,
        chroma_persist_dir: Path = DEFAULT_CHROMA_PERSIST_DIR,
        chroma_collection: str = DEFAULT_CHROMA_COLLECTION,
        embedding_spec: EmbeddingSpec | None = None,
    ) -> None:
        # Crea ambos recuperadores. La decision de usarlos o no se toma por pregunta.
        self.tabular = TabularRetriever()
        self.semantic = ChromaSemanticRetriever(
            persist_dir=chroma_persist_dir,
            collection_name=chroma_collection,
            embedding_spec=embedding_spec or default_embedding_spec(),
        )

    def retrieve(
        self,
        question: str,
        *,
        semantic_top_k: int = 5,
        tabular_limit: int = 8,
        semantic_where: dict[str, Any] | None = None,
        semantic_filter_reasons: list[str] | None = None,
        clarification: ClarificationRequest | None = None,
        tabular_titulacion: str | None = None,
        preferred_course_level: str | None = None,
        user_profile: dict[str, str] | None = None,
    ) -> RetrievalBundle:
        # Flujo central de recuperacion:
        # 1) route_question decide fuente(s),
        # 2) se aplica aclaracion si existe,
        # 3) se consultan MySQL y/o Chroma,
        # 4) todo se empaqueta en RetrievalBundle.
        decision = route_question(question)
        tabular_results: list[TabularResult] = []
        semantic_results: list[SemanticResult] = []
        active_clarification = clarification if decision.route in {"semantic", "hybrid"} else None
        # En preguntas claramente de guia se evita ruido tabular salvo que el
        # usuario pida explicitamente aula, horario o fecha.
        retrieve_tabular = decision.route in {"tabular", "hybrid"} and not _suppress_tabular_for_guide_query(question)
        if active_clarification is None and retrieve_tabular:
            # La rama tabular recibe perfil/titulacion para filtrar SQL desde el principio.
            tabular_results = self.tabular.retrieve(
                question,
                limit=tabular_limit,
                titulacion_nombre=tabular_titulacion,
                preferred_course_level=preferred_course_level,
            )
        if active_clarification is None and decision.route in {"semantic", "hybrid"}:
            # La rama semantica recibe `where` ya compuesto por query_filters.py.
            semantic_results = self.semantic.search(question, top_k=semantic_top_k, where=semantic_where)
        return RetrievalBundle(
            question=question,
            route=decision,
            semantic_where=semantic_where,
            semantic_filter_reasons=list(semantic_filter_reasons or []),
            tabular=tabular_result_to_contexts(tabular_results),
            semantic=semantic_result_to_contexts(semantic_results),
            clarification=active_clarification,
            user_profile=user_profile,
        )


def _format_row(row: dict[str, Any]) -> str:
    return ", ".join(f"{key}: {value}" for key, value in row.items() if value not in (None, ""))


def _semantic_title(result: SemanticResult) -> str:
    # Titulo legible para prompts/respuestas; conserva seccion y curso cuando ayuda.
    document_type = result.document_type
    seccion = str(result.metadata.get("seccion") or "Contenido")
    if document_type != "guia_docente":
        title = result.title or "Documento"
        curso = str(result.metadata.get("curso_academico") or "")
        parts = [title, seccion]
        if curso:
            parts.append(curso)
        return " - ".join(parts)
    codigo = result.codigo_asignatura or "sin_codigo"
    asignatura = str(result.metadata.get("nombre_asignatura") or "Asignatura")
    return f"{codigo} - {asignatura} - {seccion}"


def _suppress_tabular_for_guide_query(question: str) -> bool:
    # Las peticiones amplias de informacion si pueden beneficiarse de datos
    # tabulares junto con el contenido de guia.
    if {"informacion", "info", "datos", "resumen", "todo", "general"} & set(tokenize(question)):
        return False
    return is_guide_content_query(question) and not asks_explicit_tabular_detail(question)

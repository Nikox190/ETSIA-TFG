from __future__ import annotations

# API FastAPI del chat ETSIA: health/readiness, opciones de perfil y endpoint RAG.
# Sirve al frontend React y mantiene conversaciones en memoria.
# Esta capa no implementa retrieval: adapta HTTP a ChatRequest/ChatResponse,
# mantiene el estado conversacional y expone healthchecks para despliegue local.

from functools import lru_cache
from typing import Any

from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from rag_app.academic_course_comparison import (
    extract_academic_courses,
    looks_academic_course_comparison,
    looks_entity_only_comparison,
)
from rag_app.chroma_index import get_collection
from rag_app.config import (
    DEFAULT_CHROMA_COLLECTION,
    DEFAULT_CHROMA_PERSIST_DIR,
    DEFAULT_LLM_BASE_URL,
    DEFAULT_LLM_KEEP_ALIVE,
    DEFAULT_LLM_MAX_CONTEXT_CHARS,
    DEFAULT_LLM_MODEL,
    DEFAULT_LLM_TIMEOUT_SECONDS,
    DEFAULT_SEMANTIC_MANIFEST_PATH,
)
from rag_app.conversation_store import ConversationStore
from rag_app.embeddings import default_embedding_spec
from rag_app.llm import OllamaConfig
from rag_app.profile_options import load_profile_options
from rag_app.query_engine import AcademicQueryEngine, EngineRequest as ServiceEngineRequest
from tabular.health import check_tabular_health


app = FastAPI(title="ETSIA RAG Chat", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:5173", "http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

conversation_store = ConversationStore()


class ChatApiRequest(BaseModel):
    # Payload del frontend. degree/degree_year son preferencias de perfil que
    # chat_service.py convierte en filtros o prioridades de ordenacion.
    message: str = Field(min_length=1)
    conversation_id: str | None = None
    degree: str | None = None
    degree_year: str | None = None
    academic_course: str | None = None


class ChatApiResponse(BaseModel):
    # Contrato publico del motor agente: expone plan, cobertura y fuentes.
    conversation_id: str
    answer: str
    used_fallback: bool
    failure_reason: str | None
    planner_status: str
    planner_warning: str | None
    retrieval_status: str
    answer_status: str
    plan: dict[str, Any]
    coverage: dict[str, Any]
    sources: list[dict[str, Any]]
    clarification: dict[str, Any] | None
    warnings: list[str]
    profile_applied: dict[str, str]


def get_store() -> ConversationStore:
    # Dependencia FastAPI separada para poder sustituir el almacen en tests.
    return conversation_store


@lru_cache(maxsize=1)
def get_query_engine() -> AcademicQueryEngine:
    # El motor crea herramientas sobre MySQL, Chroma y Ollama una sola vez.
    return AcademicQueryEngine(
        chroma_persist_dir=DEFAULT_CHROMA_PERSIST_DIR,
        chroma_collection=DEFAULT_CHROMA_COLLECTION,
        embedding_spec=default_embedding_spec(),
        llm_config=OllamaConfig(
            model=DEFAULT_LLM_MODEL,
            base_url=DEFAULT_LLM_BASE_URL,
            keep_alive=DEFAULT_LLM_KEEP_ALIVE,
            timeout_seconds=DEFAULT_LLM_TIMEOUT_SECONDS,
        ),
    )


@app.get("/api/health")
def health() -> dict[str, str]:
    # Health basico de proceso: no comprueba dependencias pesadas.
    return {"status": "ok"}


@app.get("/api/ready")
def ready() -> dict[str, Any]:
    # Readiness real: comprueba MySQL tabular, manifest semantico y coleccion Chroma.
    tabular = check_tabular_health()
    checks = {
        "db": tabular.ok,
        "manifest": DEFAULT_SEMANTIC_MANIFEST_PATH.exists(),
        "chroma_dir": DEFAULT_CHROMA_PERSIST_DIR.exists(),
        "chroma_collection": False,
    }
    if checks["chroma_dir"]:
        try:
            # No basta con que exista la carpeta: la coleccion debe tener chunks.
            collection = get_collection(DEFAULT_CHROMA_PERSIST_DIR, DEFAULT_CHROMA_COLLECTION)
            checks["chroma_collection"] = collection.count() > 0
        except Exception:
            checks["chroma_collection"] = False
    return {"ready": all(checks.values()), "checks": {**checks, "tabular": tabular.checks}}


@app.get("/api/profile-options")
def profile_options() -> dict[str, Any]:
    # Opciones para los selectores del frontend; vienen de la base tabular cargada.
    try:
        options = load_profile_options()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return {
        "degrees": [{"name": item.name, "years": item.years} for item in options.degrees],
        "years": options.years,
        "academic_courses": options.academic_courses,
        "default_academic_course": options.default_academic_course,
    }


@app.post("/api/chat", response_model=ChatApiResponse)
def chat(
    request: ChatApiRequest,
    service: AcademicQueryEngine = Depends(get_query_engine),
    store: ConversationStore = Depends(get_store),
) -> ChatApiResponse:
    # Endpoint principal: recupera/crea conversacion, pasa historial y aclaracion
    # pendiente al servicio, y guarda el turno resultante para continuidad.
    message = request.message.strip()
    if not message:
        raise HTTPException(status_code=400, detail="El mensaje no puede estar vacio.")
    conversation = store.get_or_create(request.conversation_id)
    where_course = _effective_academic_course_filter(message, request.academic_course)
    try:
        response = service.answer(
            ServiceEngineRequest(
                question=message,
                use_llm=True,
                use_final_llm=True,
                llm_max_context_chars=DEFAULT_LLM_MAX_CONTEXT_CHARS,
                degree=request.degree,
                degree_year=request.degree_year,
                where_course=where_course,
                conversation_history=tuple(
                    # El historial se serializa como dicts simples para desacoplar
                    # ConversationStore de los modelos internos del prompt.
                    {"role": item.role, "content": item.content}
                    for item in conversation.messages
                ),
                pending_clarification=conversation.pending_clarification,
            )
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    store.append_turn(
        conversation.conversation_id,
        user_message=message,
        assistant_message=response.answer,
        pending_clarification=response.clarification,
    )
    return ChatApiResponse(
        conversation_id=conversation.conversation_id,
        answer=response.answer,
        used_fallback=response.used_fallback,
        failure_reason=response.failure_reason,
        planner_status=getattr(response, "planner_status", "deterministic" if response.used_fallback else "llm"),
        planner_warning=getattr(response, "planner_warning", None),
        retrieval_status=getattr(response, "retrieval_status", "partial"),
        answer_status=getattr(response, "answer_status", "deterministic"),
        plan=_serialize_plan(response),
        coverage=response.coverage.to_dict(),
        sources=[_serialize_source(item) for item in response.sources],
        clarification=_serialize_clarification(response.clarification),
        warnings=list(response.warnings),
        profile_applied=response.profile_applied,
    )


def _serialize_plan(response) -> dict[str, Any]:
    return {
        "complexity": response.plan.complexity,
        "planner": response.plan.planner,
        "planner_status": getattr(response, "planner_status", "deterministic" if response.used_fallback else "llm"),
        "retrieval_status": getattr(response, "retrieval_status", "partial"),
        "answer_status": getattr(response, "answer_status", "deterministic"),
        "steps": [
            {
                "id": item.step.id,
                "tool": item.step.tool,
                "status": item.step.status,
                "summary": item.step.summary,
            }
            for item in response.steps
        ],
    }


def _serialize_source(source) -> dict[str, Any]:
    return {
        "kind": source.kind,
        "title": source.title,
        "course": source.metadata.get("curso_academico") if source.metadata else None,
        "url": source.source_url,
    }


def _serialize_clarification(clarification) -> dict[str, Any] | None:
    # Traduce dataclasses internas a JSON consumible por el frontend.
    if clarification is None:
        return None
    if isinstance(clarification, dict):
        return clarification
    return {
        "kind": clarification.kind,
        "message": clarification.message,
        "options": [
            {
                "codigo_asignatura": option.codigo_asignatura,
                "nombre_asignatura": option.nombre_asignatura,
                "titulacion_nombre": option.titulacion_nombre,
                "curso_academico": option.curso_academico,
            }
            for option in clarification.options
        ],
    }


def _effective_academic_course_filter(question: str, academic_course: str | None) -> str | None:
    course = str(academic_course or "").strip().replace("/", "-")
    if not course:
        return None
    if _question_overrides_profile_course(question):
        return None
    return course


def _question_overrides_profile_course(question: str) -> bool:
    if _has_explicit_academic_courses(question):
        return True
    return looks_academic_course_comparison(question) and not looks_entity_only_comparison(question)


def _has_explicit_academic_courses(question: str) -> bool:
    return bool(extract_academic_courses(question))

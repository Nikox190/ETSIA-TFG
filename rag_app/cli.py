# CLI de consulta local para depurar el motor agente de consultas academicas.

import argparse
import sys
from pathlib import Path

from rag_app.config import (
    DEFAULT_CHROMA_COLLECTION,
    DEFAULT_CHROMA_PERSIST_DIR,
    DEFAULT_LLM_BASE_URL,
    DEFAULT_LLM_KEEP_ALIVE,
    DEFAULT_LLM_MAX_CONTEXT_CHARS,
    DEFAULT_LLM_MODEL,
    DEFAULT_LLM_PROVIDER,
    DEFAULT_LLM_TIMEOUT_SECONDS,
    DEFAULT_SEMANTIC_MANIFEST_PATH,
)
from rag_app.embeddings import default_embedding_spec, resolve_embedding_spec
from rag_app.llm import OllamaConfig
from rag_app.query_engine import AcademicQueryEngine, EngineRequest


def parse_args() -> argparse.Namespace:
    # Agrupa parametros de tres capas: indice semantico, filtros manuales y LLM local.
    parser = argparse.ArgumentParser(description="RAG local sobre MySQL + ChromaDB.")
    default_spec = default_embedding_spec()
    parser.add_argument("question", nargs="*", help="Pregunta que quieres hacerle al RAG.")
    parser.add_argument(
        "--persist-dir",
        default=str(DEFAULT_CHROMA_PERSIST_DIR),
        help="Ruta del indice ChromaDB persistente.",
    )
    parser.add_argument(
        "--manifest",
        default=str(DEFAULT_SEMANTIC_MANIFEST_PATH),
        help="Manifiesto semantico para inferencia de curso mas reciente.",
    )
    parser.add_argument("--collection", default=DEFAULT_CHROMA_COLLECTION, help="Nombre de la coleccion ChromaDB.")
    parser.add_argument("--top-k", type=int, default=5, help="Numero de chunks semanticos a recuperar.")
    parser.add_argument("--tabular-limit", type=int, default=25, help="Limite de filas/resultados tabulares.")
    parser.add_argument("--where-course", default=None, help="Filtro semantico por curso academico.")
    parser.add_argument("--where-codigo", default=None, help="Filtro semantico por codigo de asignatura.")
    parser.add_argument("--where-titulacion", default=None, help="Filtro semantico exacto por titulacion.")
    parser.add_argument(
        "--embedding-provider",
        default=default_spec.provider,
        choices=("sentence_transformer", "local_hash"),
        help="Proveedor de embeddings para el indice local.",
    )
    parser.add_argument("--embedding-model", default=default_spec.model_name)
    parser.add_argument("--embedding-dimensions", type=int, default=default_spec.dimensions)
    parser.add_argument("--embedding-version", default=default_spec.version)
    parser.add_argument("--embedding-batch-size", type=int, default=default_spec.batch_size)
    parser.add_argument("--use-llm", action="store_true", help="Usa un LLM local para redactar la respuesta final.")
    parser.add_argument("--llm-provider", default=DEFAULT_LLM_PROVIDER, choices=("ollama",))
    parser.add_argument("--llm-model", default=DEFAULT_LLM_MODEL)
    parser.add_argument("--llm-base-url", default=DEFAULT_LLM_BASE_URL)
    parser.add_argument("--llm-timeout", type=float, default=DEFAULT_LLM_TIMEOUT_SECONDS)
    parser.add_argument("--llm-keep-alive", default=DEFAULT_LLM_KEEP_ALIVE)
    parser.add_argument("--llm-max-context-chars", type=int, default=DEFAULT_LLM_MAX_CONTEXT_CHARS)
    return parser.parse_args()


def main() -> None:
    # Punto de entrada de depuracion del motor unico: planifica, ejecuta
    # herramientas internas y sintetiza una respuesta trazable.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()
    embedding_spec = resolve_embedding_spec(
        # La spec debe coincidir con la usada al construir ChromaDB; si no,
        # semantic.py/chroma_index.py detectaran incompatibilidad.
        provider=args.embedding_provider,
        model_name=args.embedding_model,
        dimensions=args.embedding_dimensions,
        version=args.embedding_version,
        batch_size=args.embedding_batch_size,
    )
    question = " ".join(args.question).strip()
    if not question:
        # Mensaje de ayuda operativo cuando se ejecuta sin pregunta.
        print("Uso: python main.py \"Que examenes hay de Fundamentos de Matematicas?\"")
        print("Primero debes tener construido el indice ChromaDB con rag_app.chroma_index build")
        return

    if args.llm_provider != "ollama":
        raise ValueError(f"Proveedor LLM no soportado: {args.llm_provider}")
    engine = AcademicQueryEngine(
        chroma_persist_dir=Path(args.persist_dir),
        chroma_collection=args.collection,
        embedding_spec=embedding_spec,
        llm_config=OllamaConfig(
            model=args.llm_model,
            base_url=args.llm_base_url,
            timeout_seconds=args.llm_timeout,
            keep_alive=args.llm_keep_alive,
        ),
    )
    response = engine.answer(
        EngineRequest(
            question=question,
            use_llm=args.use_llm,
            use_final_llm=args.use_llm,
            semantic_top_k=args.top_k,
            tabular_limit=args.tabular_limit,
            where_course=args.where_course,
            where_codigo=args.where_codigo,
            where_titulacion=args.where_titulacion,
        )
    )
    if response.used_fallback:
        print("[Planner agente no disponible o plan rechazado; se uso plan de emergencia validado.]")
    if response.failure_reason:
        print(f"[Motivo] {response.failure_reason}")
        print("")
    print(response.answer)
    print("")
    print(f"[Plan] complexity={response.plan.complexity} planner={response.plan.planner}")
    for item in response.steps:
        print(f"- {item.step.id}: {item.step.tool} status={item.step.status} - {item.step.summary}")
    print(f"[Cobertura] {response.coverage.status}: {response.coverage.explanation}")


if __name__ == "__main__":
    main()

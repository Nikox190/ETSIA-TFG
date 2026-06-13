from __future__ import annotations

# Construccion y consulta directa del indice ChromaDB usado por el retrieval semantico.
# Tambien valida compatibilidad del modelo de embeddings.
# Recibe semantic_chunks.jsonl de chunking.py, persiste la coleccion que consulta
# semantic.py y guarda metadata del embedding para detectar indices incompatibles.

import argparse
import json
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from rag_app.embeddings import (
    create_embedding_backend,
    default_embedding_spec,
    ensure_embedding_compatibility,
    resolve_embedding_spec,
)


DEFAULT_CHUNKS = Path("data/guias_docentes/chunks/semantic_chunks.jsonl")
LEGACY_CHUNKS = Path("data/guias_docentes/chunks/guias_docentes_chunks.jsonl")
DEFAULT_PERSIST_DIR = Path("data/vector_db/chroma")
DEFAULT_COLLECTION = "semantic_corpus"
DEFAULT_STATS = Path("data/vector_db/chroma_index_stats.json")


def load_chromadb():
    # Import diferido para que el resto del paquete pueda cargarse aunque Chroma no este instalado.
    try:
        import chromadb
    except ModuleNotFoundError as exc:
        raise RuntimeError("Falta chromadb. Instala dependencias con `pip install -r requirements.txt`.") from exc
    return chromadb


def read_chunks(path: Path) -> list[dict[str, Any]]:
    # Compatibilidad con el nombre antiguo de chunks de guias docentes.
    if not path.exists() and path == DEFAULT_CHUNKS and LEGACY_CHUNKS.exists():
        path = LEGACY_CHUNKS
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def chroma_metadata(chunk: dict[str, Any]) -> dict[str, str | int | float | bool]:
    # Chroma metadata solo acepta tipos escalares; por eso se aplana/convierte
    # todo lo necesario para filtros y visualizacion.
    fields = [
        "document_id",
        "document_type",
        "title",
        "curso_academico",
        "titulacion_nombre",
        "tipo_titulacion",
        "codigo_asignatura",
        "nombre_asignatura",
        "curso_bloque",
        "creditos",
        "cuatrimestre",
        "caracter",
        "fuente_tipo",
        "source_url",
        "source_page_url",
        "titulo_documento",
        "seccion",
        "chunk_index",
        "chunk_count_documento",
    ]
    metadata: dict[str, str | int | float | bool] = {}
    for field in fields:
        value = chunk.get(field)
        if value is None:
            metadata[field] = ""
        elif isinstance(value, (str, int, float, bool)):
            metadata[field] = value
        else:
            metadata[field] = str(value)
    nested_metadata = chunk.get("metadata_json") or {}
    if isinstance(nested_metadata, dict):
        source_metadata = nested_metadata.get("source_document_metadata") or nested_metadata
        if isinstance(source_metadata, dict):
            for key in ("category", "link_text"):
                value = source_metadata.get(key)
                metadata[key] = "" if value is None else str(value)
    metadata["texto_chars"] = len(chunk.get("texto") or "")
    return metadata


def batched(items: list[dict[str, Any]], size: int):
    for index in range(0, len(items), size):
        yield items[index : index + size]


def get_collection(
    persist_dir: Path,
    collection_name: str,
    *,
    creation_metadata: dict[str, Any] | None = None,
):
    # Punto unico de acceso a Chroma persistente. creation_metadata se usa al
    # crear indice para guardar firma de embeddings.
    chromadb = load_chromadb()
    client = chromadb.PersistentClient(path=str(persist_dir))
    return client.get_or_create_collection(
        name=collection_name,
        metadata=creation_metadata or {"hnsw:space": "cosine"},
    )


def build_chroma_index(
    *,
    chunks_path: Path,
    persist_dir: Path,
    collection_name: str,
    stats_path: Path,
    batch_size: int,
    rebuild: bool,
    embedding_provider: str | None,
    embedding_model: str | None,
    embedding_dimensions: int | None,
    embedding_version: str | None,
    embedding_batch_size: int | None,
) -> dict[str, Any]:
    # Construye o reutiliza la coleccion. Si rebuild=True borra la carpeta
    # persistente completa antes de indexar.
    if rebuild and persist_dir.exists():
        shutil.rmtree(persist_dir)

    chunks = read_chunks(chunks_path)
    # La firma del embedding queda guardada en la coleccion para detectar
    # indices incompatibles en consultas posteriores.
    embedding_spec = resolve_embedding_spec(
        provider=embedding_provider,
        model_name=embedding_model,
        dimensions=embedding_dimensions,
        version=embedding_version,
        batch_size=embedding_batch_size,
    )
    embedding_backend = create_embedding_backend(embedding_spec)
    collection = get_collection(
        persist_dir,
        collection_name,
        creation_metadata={"hnsw:space": "cosine", **embedding_spec.to_metadata()},
    )
    ensure_embedding_compatibility(collection.metadata, embedding_spec, context="indice ChromaDB")
    existing_count = collection.count()
    if existing_count and not rebuild:
        # Si ya existe indice compatible, se evita reinsertar todos los chunks.
        return write_stats(
            stats_path,
            chunks=chunks,
            indexed_count=existing_count,
            persist_dir=persist_dir,
            collection_name=collection_name,
            skipped=True,
            embedding_metadata=embedding_spec.to_metadata(),
        )

    for batch in batched(chunks, batch_size):
        # Upsert por lotes para no saturar memoria ni el backend de embeddings.
        embeddings = embedding_backend.embed_documents([chunk["texto"] for chunk in batch])
        collection.upsert(
            ids=[chunk["chunk_id"] for chunk in batch],
            documents=[chunk["texto"] for chunk in batch],
            metadatas=[chroma_metadata(chunk) for chunk in batch],
            embeddings=embeddings,
        )
    return write_stats(
        stats_path,
        chunks=chunks,
        indexed_count=collection.count(),
        persist_dir=persist_dir,
        collection_name=collection_name,
        skipped=False,
        embedding_metadata=embedding_spec.to_metadata(),
    )


def write_stats(
    stats_path: Path,
    *,
    chunks: list[dict[str, Any]],
    indexed_count: int,
    persist_dir: Path,
    collection_name: str,
    skipped: bool,
    embedding_metadata: dict[str, Any],
) -> dict[str, Any]:
    # Estadisticas del indice vectorial para auditoria y healthchecks manuales.
    by_course = Counter(chunk.get("curso_academico") for chunk in chunks)
    by_source = Counter(chunk.get("fuente_tipo") for chunk in chunks)
    by_type = Counter(chunk.get("document_type") or "guia_docente" for chunk in chunks)
    stats = {
        "collection_name": collection_name,
        "persist_dir": str(persist_dir),
        "chunks_source_count": len(chunks),
        "indexed_count": indexed_count,
        "skipped_existing_index": skipped,
        "chunks_by_document_type": dict(sorted(by_type.items())),
        "chunks_by_course": dict(sorted(by_course.items())),
        "chunks_by_source": dict(sorted(by_source.items())),
        **embedding_metadata,
    }
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    return stats


def query_chroma(
    *,
    persist_dir: Path,
    collection_name: str,
    query: str,
    top_k: int,
    where: dict[str, Any] | None = None,
    embedding_provider: str | None = None,
    embedding_model: str | None = None,
    embedding_dimensions: int | None = None,
    embedding_version: str | None = None,
    embedding_batch_size: int | None = None,
) -> dict[str, Any]:
    # Consulta directa para depurar Chroma sin pasar por router/query_filters.
    embedding_spec = resolve_embedding_spec(
        provider=embedding_provider,
        model_name=embedding_model,
        dimensions=embedding_dimensions,
        version=embedding_version,
        batch_size=embedding_batch_size,
    )
    embedding_backend = create_embedding_backend(embedding_spec)
    collection = get_collection(persist_dir, collection_name)
    ensure_embedding_compatibility(collection.metadata, embedding_spec, context="indice ChromaDB")
    return collection.query(
        query_embeddings=[embedding_backend.embed_query(query)],
        n_results=top_k,
        where=where,
        include=["documents", "metadatas", "distances"],
    )


def parse_where(raw: str | None) -> dict[str, Any] | None:
    if not raw:
        return None
    return json.loads(raw)


def merge_where_filters(
    raw: str | None,
    *,
    course: str | None,
    codigo: str | None,
    titulacion: str | None,
    document_type: str | None = None,
) -> dict[str, Any] | None:
    # Permite combinar filtros de CLI/debug con filtros calculados por el RAG.
    filters = parse_where(raw) or {}
    additions: list[dict[str, Any]] = []
    if document_type:
        additions.append({"document_type": document_type})
    if course:
        additions.append({"curso_academico": course})
    if codigo:
        additions.append({"codigo_asignatura": codigo})
    if titulacion:
        additions.append({"titulacion_nombre": titulacion})
    if not filters:
        if not additions:
            return None
        return additions[0] if len(additions) == 1 else {"$and": additions}
    if additions:
        existing = [filters]
        if set(filters) == {"$and"} and isinstance(filters.get("$and"), list):
            existing = list(filters["$and"])
        return {"$and": [*existing, *additions]}
    return filters


def parse_args() -> argparse.Namespace:
    # Subcomandos de mantenimiento: build crea indice, query inspecciona resultados.
    parser = argparse.ArgumentParser(description="Construye y consulta una base vectorial ChromaDB.")
    default_spec = default_embedding_spec()
    subparsers = parser.add_subparsers(dest="command", required=True)

    build = subparsers.add_parser("build", help="Indexa chunks en ChromaDB.")
    build.add_argument("--chunks", default=str(DEFAULT_CHUNKS))
    build.add_argument("--persist-dir", default=str(DEFAULT_PERSIST_DIR))
    build.add_argument("--collection", default=DEFAULT_COLLECTION)
    build.add_argument("--stats", default=str(DEFAULT_STATS))
    build.add_argument("--batch-size", type=int, default=512)
    build.add_argument("--rebuild", action="store_true")
    build.add_argument(
        "--embedding-provider",
        default=default_spec.provider,
        choices=("sentence_transformer", "local_hash"),
    )
    build.add_argument("--embedding-model", default=default_spec.model_name)
    build.add_argument("--embedding-dimensions", type=int, default=default_spec.dimensions)
    build.add_argument("--embedding-version", default=default_spec.version)
    build.add_argument("--embedding-batch-size", type=int, default=default_spec.batch_size)

    query = subparsers.add_parser("query", help="Consulta la coleccion ChromaDB.")
    query.add_argument("text")
    query.add_argument("--persist-dir", default=str(DEFAULT_PERSIST_DIR))
    query.add_argument("--collection", default=DEFAULT_COLLECTION)
    query.add_argument("--top-k", type=int, default=5)
    query.add_argument("--where", default=None, help='Filtro JSON de Chroma. Ej: {"curso_academico":"2025-2026"}')
    query.add_argument("--where-course", default=None, help="Filtro por curso academico.")
    query.add_argument("--where-document-type", default=None, help="Filtro por tipo documental.")
    query.add_argument("--where-codigo", default=None, help="Filtro por codigo de asignatura.")
    query.add_argument("--where-titulacion", default=None, help="Filtro exacto por nombre de titulacion.")
    query.add_argument(
        "--embedding-provider",
        default=default_spec.provider,
        choices=("sentence_transformer", "local_hash"),
    )
    query.add_argument("--embedding-model", default=default_spec.model_name)
    query.add_argument("--embedding-dimensions", type=int, default=default_spec.dimensions)
    query.add_argument("--embedding-version", default=default_spec.version)
    query.add_argument("--embedding-batch-size", type=int, default=default_spec.batch_size)

    return parser.parse_args()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()
    if args.command == "build":
        stats = build_chroma_index(
            chunks_path=Path(args.chunks),
            persist_dir=Path(args.persist_dir),
            collection_name=args.collection,
            stats_path=Path(args.stats),
            batch_size=args.batch_size,
            rebuild=args.rebuild,
            embedding_provider=args.embedding_provider,
            embedding_model=args.embedding_model,
            embedding_dimensions=args.embedding_dimensions,
            embedding_version=args.embedding_version,
            embedding_batch_size=args.embedding_batch_size,
        )
        print(json.dumps(stats, ensure_ascii=False, indent=2))
        return

    result = query_chroma(
        persist_dir=Path(args.persist_dir),
        collection_name=args.collection,
        query=args.text,
        top_k=args.top_k,
        where=merge_where_filters(
            args.where,
            course=args.where_course,
            codigo=args.where_codigo,
            titulacion=args.where_titulacion,
            document_type=args.where_document_type,
        ),
        embedding_provider=args.embedding_provider,
        embedding_model=args.embedding_model,
        embedding_dimensions=args.embedding_dimensions,
        embedding_version=args.embedding_version,
        embedding_batch_size=args.embedding_batch_size,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

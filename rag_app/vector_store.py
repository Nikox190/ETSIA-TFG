# Vector store local legacy basado en sqlite/embeddings hash.
# Se conserva para pruebas o compatibilidad frente al indice ChromaDB actual.
# No participa en el flujo web principal: RetrievalLayer usa ChromaSemanticRetriever.
# Este modulo indexa fuentes tabulares crudas desde MySQL en sqlite.

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from database.connection import connect_tabular_db
from rag_app.embeddings import EmbeddingSpec, create_embedding_backend, default_embedding_spec
from rag_app.text_utils import chunk_text, compact_json_text, cosine_similarity, normalize_text, tokenize


@dataclass(frozen=True)
class SemanticHit:
    # Resultado legacy usado por answering.build_answer().
    score: float
    source_id: int
    tipo_fuente: str
    relative_path: str
    text: str


class LocalVectorStore:
    def __init__(self, index_path: Path, *, embedding_spec: EmbeddingSpec | None = None) -> None:
        # Permite usar la spec actual o la legacy hash en pruebas.
        self.index_path = index_path
        self.embedding_spec = embedding_spec or default_embedding_spec()
        self.embedding_backend = create_embedding_backend(self.embedding_spec)

    def build(self, *, rebuild: bool = False) -> int:
        # Construye una tabla sqlite de chunks desde fuentes_scrapeo.
        with sqlite3.connect(self.index_path) as index_conn:
            if rebuild:
                index_conn.execute("DROP TABLE IF EXISTS document_chunks")
            index_conn.execute(
                """
                CREATE TABLE IF NOT EXISTS document_chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source_id INTEGER NOT NULL,
                    tipo_fuente TEXT NOT NULL,
                    relative_path TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    embedding_json TEXT NOT NULL,
                    embedding_signature TEXT NOT NULL,
                    UNIQUE(source_id, chunk_index)
                )
                """
            )
            pragma = index_conn.execute("PRAGMA table_info(document_chunks)").fetchall()
            column_names = {row[1] for row in pragma}
            if "embedding_signature" not in column_names:
                index_conn.execute(
                    "ALTER TABLE document_chunks ADD COLUMN embedding_signature TEXT NOT NULL DEFAULT ''"
                )
            existing = index_conn.execute("SELECT COUNT(*) FROM document_chunks").fetchone()[0]
            if existing and not rebuild:
                # Evita mezclar embeddings de proveedores distintos en el mismo indice.
                signature = index_conn.execute(
                    """
                    SELECT embedding_signature
                    FROM document_chunks
                    WHERE embedding_signature != ''
                    LIMIT 1
                    """
                ).fetchone()
                if signature is not None and signature[0] != self.embedding_spec.signature:
                    raise RuntimeError(
                        f"El indice local fue creado con `{signature[0]}` y ahora se solicita "
                        f"`{self.embedding_spec.signature}`. Reconstruyelo con `--rebuild-index`."
                    )
                return existing

            with connect_tabular_db() as data_conn:
                # Fuente de datos: documentos/fuentes cargados por tabular.loader.
                rows = data_conn.execute(
                    """
                    SELECT id, tipo_fuente, relative_path, payload_json
                    FROM fuentes_scrapeo
                    ORDER BY id
                    """
                ).fetchall()

            inserted = 0
            for row in rows:
                # Cada payload JSON se aplana a texto y se trocea antes de embeddear.
                text = compact_json_text(row["payload_json"])
                chunks = chunk_text(text)
                embeddings = self.embedding_backend.embed_documents(chunks)
                for chunk_index, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
                    index_conn.execute(
                        """
                        INSERT OR REPLACE INTO document_chunks (
                            source_id, tipo_fuente, relative_path, chunk_index, text, embedding_json, embedding_signature
                        ) VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            row["id"],
                            row["tipo_fuente"],
                            row["relative_path"],
                            chunk_index,
                            chunk,
                            json.dumps(embedding),
                            self.embedding_spec.signature,
                        ),
                    )
                    inserted += 1
            index_conn.commit()
            return inserted

    def search(self, query: str, *, limit: int = 5) -> list[SemanticHit]:
        # Busqueda brute-force en sqlite: cosine + cobertura lexical simple.
        query_embedding = self.embedding_backend.embed_query(query)
        query_tokens = [token for token in tokenize(query) if len(token) > 3]
        with sqlite3.connect(self.index_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                """
                SELECT source_id, tipo_fuente, relative_path, text, embedding_json
                FROM document_chunks
                """
            ).fetchall()

        hits: list[SemanticHit] = []
        for row in rows:
            embedding = json.loads(row["embedding_json"])
            normalized_text = normalize_text(row["text"])
            token_hits = sum(1 for token in query_tokens if token in normalized_text)
            token_coverage = token_hits / len(query_tokens) if query_tokens else 0.0
            score = cosine_similarity(query_embedding, embedding) + token_coverage
            if score <= 0:
                continue
            hits.append(
                SemanticHit(
                    score=score,
                    source_id=row["source_id"],
                    tipo_fuente=row["tipo_fuente"],
                    relative_path=row["relative_path"],
                    text=row["text"],
                )
            )
        hits.sort(key=lambda hit: hit.score, reverse=True)
        return hits[:limit]

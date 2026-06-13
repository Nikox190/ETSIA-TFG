from __future__ import annotations

# Abstraccion de embeddings locales para ChromaDB, con firma de compatibilidad.
# Usa sentence-transformers en runtime y fallback determinista para pruebas.
# chroma_index.py y semantic.py deben compartir exactamente la misma EmbeddingSpec;
# por eso se serializa una firma en la coleccion Chroma.

import argparse
import math
import os
from collections import Counter
from dataclasses import dataclass
from hashlib import blake2b
from typing import Any

from rag_app.text_utils import tokenize


@dataclass(slots=True, frozen=True)
class EmbeddingSpec:
    # Descripcion completa del embedding usado para construir/consultar indices.
    provider: str
    model_name: str
    dimensions: int
    version: str
    batch_size: int = 32

    @property
    def signature(self) -> str:
        return f"{self.provider}:{self.model_name}:{self.version}"

    def to_metadata(self) -> dict[str, Any]:
        return {
            "embedding_provider": self.provider,
            "embedding_model": self.model_name,
            "embedding_dimensions": self.dimensions,
            "embedding_version": self.version,
            "embedding_signature": self.signature,
            "embedding_batch_size": self.batch_size,
        }


class EmbeddingBackend:
    # Interfaz comun para backend real y backend determinista de pruebas.
    def __init__(self, spec: EmbeddingSpec) -> None:
        self.spec = spec

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


class HashEmbeddingBackend(EmbeddingBackend):
    # Backend sin dependencias externas; util para tests y compatibilidad legacy.
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [_hashed_embedding(text, dimensions=self.spec.dimensions) for text in texts]


class SentenceTransformerEmbeddingBackend(EmbeddingBackend):
    def __init__(self, spec: EmbeddingSpec) -> None:
        super().__init__(spec)
        self._model = None

    def _load_model(self):
        # Carga perezosa para no inicializar el modelo al importar el modulo.
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import SentenceTransformer
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "Falta sentence-transformers. Instala dependencias con "
                "`pip install -r requirements.txt`."
            ) from exc
        cache_folder = os.getenv("SENTENCE_TRANSFORMERS_HOME") or os.getenv("HF_HOME")
        local_files_only = _default_local_files_only()
        # Por defecto trabaja offline para evitar descargas inesperadas en runtime.
        try:
            self._model = SentenceTransformer(
                self.spec.model_name,
                cache_folder=cache_folder or None,
                local_files_only=local_files_only,
            )
        except Exception as exc:
            if local_files_only:
                raise RuntimeError(
                    "No se pudo cargar el modelo de embeddings desde cache local. "
                    "Ejecuta `python start_local_rag.py` para preparar el entorno o define "
                    "`RAG_EMBEDDINGS_ALLOW_NETWORK=1` si quieres permitir descarga remota."
                ) from exc
            raise
        actual_dimensions = self._infer_dimensions(self._model)
        if actual_dimensions != self.spec.dimensions:
            raise RuntimeError(
                f"El modelo `{self.spec.model_name}` genera vectores de {actual_dimensions} dimensiones, "
                f"pero la configuracion pide {self.spec.dimensions}. Ajusta `--embedding-dimensions` o la spec."
            )
        return self._model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._load_model()
        vectors = model.encode(
            texts,
            batch_size=self.spec.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return [vector.tolist() for vector in vectors]

    @staticmethod
    def _infer_dimensions(model: Any) -> int:
        get_dimension = getattr(model, "get_embedding_dimension", None)
        if not callable(get_dimension):
            get_dimension = getattr(model, "get_sentence_embedding_dimension", None)
        if callable(get_dimension):
            value = get_dimension()
            if isinstance(value, int) and value > 0:
                return value
        return len(model.encode(["dimension probe"], normalize_embeddings=True, convert_to_numpy=True)[0])


def default_embedding_spec() -> EmbeddingSpec:
    # Spec principal del proyecto para corpus semantico multilingue.
    return EmbeddingSpec(
        provider="sentence_transformer",
        model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        dimensions=384,
        version="v1",
        batch_size=32,
    )


def legacy_hash_embedding_spec() -> EmbeddingSpec:
    # Spec antigua usada por el vector store local hash.
    return EmbeddingSpec(
        provider="local_hash",
        model_name="local_hash_v1",
        dimensions=256,
        version="v1",
        batch_size=256,
    )


def resolve_embedding_spec(
    *,
    provider: str | None,
    model_name: str | None = None,
    dimensions: int | None = None,
    version: str | None = None,
    batch_size: int | None = None,
) -> EmbeddingSpec:
    # Normaliza parametros CLI/config en una spec concreta.
    provider = (provider or default_embedding_spec().provider).strip().lower()
    if provider == "sentence_transformer":
        default = default_embedding_spec()
        return EmbeddingSpec(
            provider=provider,
            model_name=model_name or default.model_name,
            dimensions=dimensions or default.dimensions,
            version=version or default.version,
            batch_size=batch_size or default.batch_size,
        )
    if provider == "local_hash":
        default = legacy_hash_embedding_spec()
        return EmbeddingSpec(
            provider=provider,
            model_name=model_name or default.model_name,
            dimensions=dimensions or default.dimensions,
            version=version or default.version,
            batch_size=batch_size or default.batch_size,
        )
    raise ValueError(f"Proveedor de embeddings no soportado: {provider}")


def create_embedding_backend(spec: EmbeddingSpec) -> EmbeddingBackend:
    # Factory usada por Chroma, semantic retriever y healthcheck.
    if spec.provider == "sentence_transformer":
        return SentenceTransformerEmbeddingBackend(spec)
    if spec.provider == "local_hash":
        return HashEmbeddingBackend(spec)
    raise ValueError(f"Proveedor de embeddings no soportado: {spec.provider}")


def ensure_embedding_compatibility(
    metadata: dict[str, Any] | None,
    spec: EmbeddingSpec,
    *,
    context: str,
) -> None:
    # Un indice con firma distinta puede devolver resultados incoherentes.
    if not metadata:
        return
    existing_signature = str(metadata.get("embedding_signature") or "").strip()
    if existing_signature and existing_signature != spec.signature:
        raise RuntimeError(
            f"El {context} fue creado con `{existing_signature}` y ahora se solicita "
            f"`{spec.signature}`. Reconstruye el indice con la misma configuracion o usa `--rebuild`."
        )


def embedding_healthcheck(spec: EmbeddingSpec) -> dict[str, Any]:
    # Valida que el backend carga y produce vectores con la dimension esperada.
    backend = create_embedding_backend(spec)
    sample = backend.embed_query("evaluacion continua y bibliografia")
    return {
        **spec.to_metadata(),
        "vector_length": len(sample),
        "sample_ok": bool(sample),
    }


def parse_args() -> argparse.Namespace:
    default = default_embedding_spec()
    parser = argparse.ArgumentParser(description="Valida la configuracion de embeddings del proyecto.")
    parser.add_argument(
        "--provider",
        default=default.provider,
        choices=("sentence_transformer", "local_hash"),
    )
    parser.add_argument("--model", default=default.model_name)
    parser.add_argument("--dimensions", type=int, default=default.dimensions)
    parser.add_argument("--version", default=default.version)
    parser.add_argument("--batch-size", type=int, default=default.batch_size)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    spec = resolve_embedding_spec(
        provider=args.provider,
        model_name=args.model,
        dimensions=args.dimensions,
        version=args.version,
        batch_size=args.batch_size,
    )
    print(embedding_healthcheck(spec))


def _hashed_embedding(text: str, *, dimensions: int) -> list[float]:
    # Hashing vectorial normalizado: determinista y barato, pero no semantico.
    vector = [0.0] * dimensions
    counts = Counter(tokenize(text))
    for token, count in counts.items():
        digest = blake2b(token.encode("utf-8"), digest_size=8).digest()
        bucket = int.from_bytes(digest[:4], "big") % dimensions
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vector[bucket] += sign * (1.0 + math.log(count))
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0:
        return vector
    return [value / norm for value in vector]


def _env_truthy(name: str) -> bool:
    value = os.getenv(name, "").strip().lower()
    return value in {"1", "true", "yes", "on"}


def _default_local_files_only() -> bool:
    # Protege ejecuciones locales/servidor de descargas remotas salvo opt-in explicito.
    if _env_truthy("RAG_EMBEDDINGS_ALLOW_NETWORK"):
        return False
    return (
        _env_truthy("RAG_EMBEDDINGS_OFFLINE")
        or _env_truthy("HF_HUB_OFFLINE")
        or _env_truthy("TRANSFORMERS_OFFLINE")
        or True
    )


if __name__ == "__main__":
    main()

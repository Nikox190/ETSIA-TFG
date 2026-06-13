# Utilidades de texto compartidas por routing, busqueda local y normalizacion.
# Son funciones de bajo nivel usadas por casi toda la capa RAG: router.py,
# entity_filters.py, tabular.py, semantic.py y los indices legacy/vectoriales.

import json
import math
import re
import unicodedata
from collections import Counter
from hashlib import blake2b
from typing import Any


TOKEN_RE = re.compile(r"[a-zA-Z0-9_áéíóúüñÁÉÍÓÚÜÑ]+")
STOPWORDS = {
    "a", "al", "con", "de", "del", "el", "en", "es", "la", "las", "lo",
    "los", "para", "por", "que", "un", "una", "y", "o", "sobre", "cual",
    "cuál", "cuando", "cuándo", "donde", "dónde", "hay", "tengo", "tiene",
}


def normalize_text(value: str) -> str:
    # Normalizacion comun: minusculas y sin acentos para comparar preguntas,
    # nombres de asignatura y aliases sin depender de variantes ortograficas.
    value = unicodedata.normalize("NFKD", value.lower())
    return "".join(char for char in value if not unicodedata.combining(char))


def tokenize(value: str) -> list[str]:
    # Tokenizacion ligera para heuristicas; no pretende ser NLP completo,
    # solo eliminar palabras vacias frecuentes en preguntas academicas.
    normalized = normalize_text(value)
    return [token for token in TOKEN_RE.findall(normalized) if token not in STOPWORDS]


def flatten_json(value: Any, *, prefix: str = "") -> list[str]:
    # Aplana payloads estructurados para el indice vectorial legacy sqlite.
    if isinstance(value, dict):
        lines = []
        for key, item in value.items():
            next_prefix = f"{prefix}.{key}" if prefix else str(key)
            lines.extend(flatten_json(item, prefix=next_prefix))
        return lines
    if isinstance(value, list):
        lines = []
        for index, item in enumerate(value):
            lines.extend(flatten_json(item, prefix=f"{prefix}[{index}]"))
        return lines
    if value is None or value == "":
        return []
    return [f"{prefix}: {value}"]


def compact_json_text(raw_json: str) -> str:
    # Convierte JSON tabular a texto lineal; si no es JSON valido, conserva el original.
    try:
        data = json.loads(raw_json)
    except json.JSONDecodeError:
        return raw_json
    return "\n".join(flatten_json(data))


def chunk_text(text: str, *, max_chars: int = 1800) -> list[str]:
    # Troceo simple por lineas usado por vector_store.py; el corpus semantico
    # moderno usa chunking.py, que conserva secciones y metadatos.
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0
    for line in lines:
        line_len = len(line) + 1
        if current and current_len + line_len > max_chars:
            chunks.append("\n".join(current))
            current = []
            current_len = 0
        current.append(line)
        current_len += line_len
    if current:
        chunks.append("\n".join(current))
    return chunks


def hashed_embedding(text: str, *, dimensions: int = 256) -> list[float]:
    # Embedding determinista de respaldo para pruebas sin modelos externos.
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


def cosine_similarity(left: list[float], right: list[float]) -> float:
    # Similaridad basica para el vector store legacy; Chroma usa su propia distancia.
    return sum(a * b for a, b in zip(left, right))

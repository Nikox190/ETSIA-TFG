from __future__ import annotations

# Convierte documentos semanticos en chunks normalizados para ChromaDB.
# Maneja guias, normativa y plazos desde el manifiesto del corpus.
# Entrada: manifest.json generado por scrapper.semantic.pipeline. Salida:
# semantic_chunks.jsonl consumido por chroma_index.py y por actualizaciones incrementales.

import argparse
import json
import re
from collections import Counter
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any


DEFAULT_MANIFEST = Path("data/guias_docentes/manifest.json")
DEFAULT_OUTPUT = Path("data/guias_docentes/chunks/semantic_chunks.jsonl")
DEFAULT_STATS = Path("data/guias_docentes/chunks/semantic_chunks_stats.json")
LEGACY_OUTPUT = Path("data/guias_docentes/chunks/guias_docentes_chunks.jsonl")


@dataclass(slots=True)
class SemanticChunk:
    # Unidad indexable en ChromaDB. Combina texto, metadatos normalizados y
    # campos academicos que luego se usan en filtros Chroma.
    chunk_id: str
    document_id: str
    document_type: str
    title: str
    source_url: str
    source_page_url: str | None
    fuente_tipo: str
    seccion: str
    chunk_index: int
    chunk_count_documento: int
    texto: str
    metadata_json: dict[str, Any]
    curso_academico: str = ""
    titulacion_nombre: str = ""
    tipo_titulacion: str | None = None
    codigo_asignatura: str = ""
    nombre_asignatura: str = ""
    curso_bloque: str | None = None
    creditos: str | None = None
    cuatrimestre: str | None = None
    caracter: str | None = None


GuiaChunk = SemanticChunk


def stable_id(*parts: str | None) -> str:
    # Identificador estable entre ejecuciones para documentos/chunks derivados
    # de los mismos metadatos y texto.
    digest = sha256()
    for part in parts:
        digest.update((part or "").encode("utf-8", errors="ignore"))
        digest.update(b"\0")
    return digest.hexdigest()


def clean_chunk_text(text: str) -> str:
    # Normaliza saltos y espacios antes de partir o indexar.
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    lines = [line for line in lines if line]
    return "\n".join(lines).strip()


def split_long_text(text: str, *, max_chars: int, overlap_chars: int) -> list[str]:
    # Trocea preservando parrafos cuando es posible; el overlap reduce cortes
    # bruscos de contexto para el embedding y el LLM.
    text = clean_chunk_text(text)
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    paragraphs = [part.strip() for part in re.split(r"\n{2,}", text) if part.strip()]
    if len(paragraphs) <= 1:
        paragraphs = [line.strip() for line in text.splitlines() if line.strip()]

    chunks: list[str] = []
    current: list[str] = []
    current_len = 0
    for paragraph in paragraphs:
        paragraph_len = len(paragraph) + 2
        if current and current_len + paragraph_len > max_chars:
            chunks.append("\n\n".join(current))
            current = _overlap_tail(chunks[-1], overlap_chars)
            current_len = sum(len(part) + 2 for part in current)
        if paragraph_len > max_chars:
            if current:
                chunks.append("\n\n".join(current))
                current = []
                current_len = 0
            chunks.extend(_split_oversized_paragraph(paragraph, max_chars=max_chars, overlap_chars=overlap_chars))
            continue
        current.append(paragraph)
        current_len += paragraph_len

    if current:
        chunks.append("\n\n".join(current))
    return [clean_chunk_text(chunk) for chunk in chunks if clean_chunk_text(chunk)]


def _overlap_tail(text: str, overlap_chars: int) -> list[str]:
    if overlap_chars <= 0:
        return []
    tail = text[-overlap_chars:].strip()
    if not tail:
        return []
    return [tail]


def _split_oversized_paragraph(paragraph: str, *, max_chars: int, overlap_chars: int) -> list[str]:
    chunks = []
    start = 0
    step = max(max_chars - overlap_chars, 1)
    while start < len(paragraph):
        chunks.append(paragraph[start : start + max_chars].strip())
        start += step
    return [chunk for chunk in chunks if chunk]


def iter_course_documents(manifest_path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    return iter_semantic_documents(manifest_path)


def iter_semantic_documents(manifest_path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    # Lee formato nuevo de manifest (sources: guides/regulations/deadlines) y
    # formato legacy (courses) para mantener compatibilidad con corpus antiguos.
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    documents: list[dict[str, Any]] = []
    if "sources" in manifest:
        sources = manifest.get("sources") or {}
        for course in sources.get("guides") or []:
            documents.extend(_read_documents_path(_resolve_manifest_path(manifest_path, course.get("output"))))
        for source_name in ("regulations", "deadlines"):
            source = sources.get(source_name) or {}
            documents.extend(_read_documents_path(_resolve_manifest_path(manifest_path, source.get("output"))))
    else:
        for course in manifest.get("courses", []):
            documents.extend(_read_documents_path(_resolve_manifest_path(manifest_path, course.get("output"))))
    return manifest, documents


def _resolve_manifest_path(manifest_path: Path, raw_path: Any) -> Path:
    # Resuelve rutas de output del manifest, que pueden ser absolutas o relativas.
    path = Path(str(raw_path or ""))
    if path.is_absolute() or path.exists():
        return path
    candidate = manifest_path.parent / path
    return candidate if candidate.exists() else path


def _read_documents_path(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def section_items(document: dict[str, Any]) -> list[tuple[str, str]]:
    # Prefiere secciones parseadas por el scraper; si faltan o son incompletas,
    # usa texto completo como fallback para no perder contenido documental.
    sections = document.get("sections") or document.get("secciones") or {}
    items = []
    if isinstance(sections, dict):
        for title, text in sections.items():
            raw_title = str(title or "Contenido")
            raw_text = str(text or "")
            if _section_title_contains_content(raw_title):
                raw_text = "\n".join(part for part in (raw_title, raw_text) if part.strip())
            clean = clean_chunk_text(raw_text)
            if clean:
                items.append((raw_title, clean))
    if items:
        full_text = clean_chunk_text(str(document.get("text") or document.get("texto_completo_limpio") or ""))
        if _needs_full_text_fallback(document, items, full_text):
            items.append(("Contenido", full_text))
        return items
    text = document.get("text") or document.get("texto_completo_limpio") or ""
    return [("Contenido", clean_chunk_text(text))]


def _section_title_contains_content(title: str) -> bool:
    cleaned = clean_chunk_text(title)
    if len(cleaned) > 120:
        return True
    if re.search(r"[.;:]\s+\S+", cleaned) and len(cleaned.split()) > 12:
        return True
    return False


def _needs_full_text_fallback(document: dict[str, Any], items: list[tuple[str, str]], full_text: str) -> bool:
    # Para normativa/plazos se anade el texto completo si las secciones parecen
    # haber omitido frases clave conocidas.
    if str(document.get("document_type") or "guia_docente") == "guia_docente":
        return False
    if len(full_text) < 120:
        return False
    section_blob = "\n".join(text for _title, text in items)
    if len(full_text) > len(section_blob) * 1.08:
        return True
    full_norm = full_text.lower()
    section_norm = section_blob.lower()
    important_markers = (
        "dos primeras semanas",
        "10 días hábiles",
        "10 dias habiles",
        "más del 70%",
        "mas del 70%",
        "secretaría de dirección",
        "secretaria de direccion",
        "un crédito por cada 25 horas",
        "un credito por cada 25 horas",
    )
    return any(marker in full_norm and marker not in section_norm for marker in important_markers)


def normalize_section_title(title: str) -> str:
    # Evita que parrafos largos detectados como "titulo" acaben contaminando
    # la metadata seccion del chunk.
    title = clean_chunk_text(title).strip(" .:-")
    if not title:
        return "Contenido"
    lowered = title.lower()
    if len(title) > 80:
        return "Contenido"
    if title.isupper() and len(title.split()) > 7:
        return "Contenido"
    trusted_keywords = (
        "contenido",
        "competencia",
        "objetivo",
        "resultado",
        "metodolog",
        "bibliograf",
        "evaluaci",
        "recomend",
        "convocatoria",
        "organización docente",
        "organizacion docente",
        "descripción",
        "descripcion",
        "datos de la asignatura",
        "profesorado",
        "normativa",
        "reglamento",
        "plazo",
        "matricula",
        "matrícula",
        "solicitud",
        "tfg",
        "tfm",
    )
    if re.match(r"^\d+(\.\d+)*\s+", title):
        return title
    if any(keyword in lowered for keyword in trusted_keywords):
        return title
    return title


def build_chunks_for_document(
    document: dict[str, Any],
    *,
    max_chars: int,
    overlap_chars: int,
    min_chars: int,
) -> list[SemanticChunk]:
    # Funcion reutilizada tanto por generate_chunks como por automation.update_controller
    # para actualizar chunks de documentos concretos sin reconstruir todo.
    normalized = _normalize_document(document)
    # Las secciones dan mejor contexto que partir siempre el texto completo.
    raw_chunks: list[tuple[str, str]] = []
    for section_title, section_text in section_items(document):
        section_title = normalize_section_title(section_title)
        for text in split_long_text(section_text, max_chars=max_chars, overlap_chars=overlap_chars):
            if len(text) >= min_chars:
                raw_chunks.append((section_title, text))

    chunks: list[SemanticChunk] = []
    total = len(raw_chunks)
    for index, (section_title, text) in enumerate(raw_chunks):
        chunk_id = stable_id(normalized["document_id"], section_title, str(index), text[:200])
        metadata = dict(normalized["metadata_json"])
        metadata.update({"source_document_metadata": normalized["source_document_metadata"], "texto_chars": len(text)})
        chunks.append(
            SemanticChunk(
                chunk_id=chunk_id,
                document_id=normalized["document_id"],
                document_type=normalized["document_type"],
                title=normalized["title"],
                source_url=normalized["source_url"],
                source_page_url=normalized["source_page_url"],
                fuente_tipo=normalized["fuente_tipo"],
                seccion=section_title,
                chunk_index=index,
                chunk_count_documento=total,
                texto=text,
                metadata_json=metadata,
                curso_academico=normalized["curso_academico"],
                titulacion_nombre=normalized["titulacion_nombre"],
                tipo_titulacion=normalized["tipo_titulacion"],
                codigo_asignatura=normalized["codigo_asignatura"],
                nombre_asignatura=normalized["nombre_asignatura"],
                curso_bloque=normalized["curso_bloque"],
                creditos=normalized["creditos"],
                cuatrimestre=normalized["cuatrimestre"],
                caracter=normalized["caracter"],
            )
        )
    return chunks


def _normalize_document(document: dict[str, Any]) -> dict[str, Any]:
    # Unifica los distintos formatos de documentos semanticos: guias docentes,
    # normativa y plazos pueden traer metadatos en sitios diferentes.
    metadata = dict(document.get("metadata_json") or {})
    academic = dict(metadata.get("academic") or {})
    document_type = str(document.get("document_type") or "guia_docente")
    source_url = str(document.get("source_url") or "")
    curso_academico = str(document.get("curso_academico") or academic.get("curso_academico") or metadata.get("curso_academico") or "")
    titulacion_nombre = str(document.get("titulacion_nombre") or academic.get("titulacion_nombre") or "")
    codigo_asignatura = str(document.get("codigo_asignatura") or academic.get("codigo_asignatura") or "")
    title = str(document.get("title") or document.get("titulo_documento") or document.get("nombre_asignatura") or "Documento")
    if document.get("document_id"):
        document_id = str(document["document_id"])
    elif document_type == "guia_docente":
        document_id = stable_id(curso_academico, titulacion_nombre, codigo_asignatura, source_url)
    else:
        document_id = stable_id(document_type, source_url, title)
    return {
        "document_id": document_id,
        "document_type": document_type,
        "title": title,
        "source_url": source_url,
        "source_page_url": document.get("source_page_url"),
        "fuente_tipo": str(document.get("fuente_tipo") or ""),
        "metadata_json": metadata,
        "source_document_metadata": metadata,
        "curso_academico": curso_academico,
        "titulacion_nombre": titulacion_nombre,
        "tipo_titulacion": document.get("tipo_titulacion") or academic.get("tipo_titulacion"),
        "codigo_asignatura": codigo_asignatura,
        "nombre_asignatura": str(document.get("nombre_asignatura") or academic.get("nombre_asignatura") or ""),
        "curso_bloque": document.get("curso_bloque") or academic.get("curso_bloque"),
        "creditos": document.get("creditos") or academic.get("creditos"),
        "cuatrimestre": document.get("cuatrimestre") or academic.get("cuatrimestre"),
        "caracter": document.get("caracter") or academic.get("caracter"),
    }


def write_chunks(chunks: list[SemanticChunk], output_path: Path) -> None:
    # JSONL estable para Chroma: una linea por chunk.
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as handle:
        for chunk in chunks:
            handle.write(json.dumps(asdict(chunk), ensure_ascii=False, sort_keys=True))
            handle.write("\n")


def build_stats(manifest: dict[str, Any], documents: list[dict[str, Any]], chunks: list[SemanticChunk]) -> dict[str, Any]:
    # Estadisticas de calidad/cobertura para revisar corpus antes de indexar.
    lengths = [len(chunk.texto) for chunk in chunks]
    by_course = Counter(chunk.curso_academico for chunk in chunks)
    by_source = Counter(chunk.fuente_tipo for chunk in chunks)
    by_type = Counter(chunk.document_type for chunk in chunks)
    by_section = Counter(chunk.seccion for chunk in chunks)
    docs_by_course = Counter(_normalize_document(doc)["curso_academico"] for doc in documents)
    docs_by_type = Counter(str(doc.get("document_type") or "guia_docente") for doc in documents)
    return {
        "manifest_kind": manifest.get("kind"),
        "documents_read": len(documents),
        "documents_by_document_type": dict(sorted(docs_by_type.items())),
        "chunks_generated": len(chunks),
        "chunks_by_document_type": dict(sorted(by_type.items())),
        "chunks_by_course": dict(sorted(by_course.items())),
        "documents_by_course": dict(sorted(docs_by_course.items())),
        "chunks_by_source": dict(sorted(by_source.items())),
        "chars_min": min(lengths) if lengths else 0,
        "chars_avg": round(sum(lengths) / len(lengths), 2) if lengths else 0,
        "chars_max": max(lengths) if lengths else 0,
        "top_sections": by_section.most_common(25),
    }


def generate_chunks(
    *,
    manifest_path: Path,
    output_path: Path,
    stats_path: Path,
    max_chars: int,
    overlap_chars: int,
    min_chars: int,
) -> dict[str, Any]:
    manifest, documents = iter_semantic_documents(manifest_path)
    # Cada documento se trocea de forma estable para poder actualizar Chroma
    # por document_id sin reconstruir todo el corpus.
    chunks: list[SemanticChunk] = []
    for document in documents:
        chunks.extend(
            build_chunks_for_document(
                document,
                max_chars=max_chars,
                overlap_chars=overlap_chars,
                min_chars=min_chars,
            )
        )
    write_chunks(chunks, output_path)
    stats = build_stats(manifest, documents, chunks)
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    return stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Genera chunks semanticos desde el corpus mixto.")
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--stats", default=str(DEFAULT_STATS))
    parser.add_argument("--max-chars", type=int, default=1800)
    parser.add_argument("--overlap-chars", type=int, default=180)
    parser.add_argument("--min-chars", type=int, default=120)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    stats = generate_chunks(
        manifest_path=Path(args.manifest),
        output_path=Path(args.output),
        stats_path=Path(args.stats),
        max_chars=args.max_chars,
        overlap_chars=args.overlap_chars,
        min_chars=args.min_chars,
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

from __future__ import annotations

# Modelos de documentos semanticos y metadatos de guias docentes.
# Son la frontera entre scraping, JSONL, chunking e indice vectorial.
# Los parsers rellenan estas estructuras, los exportadores las serializan y
# rag_app.chunking espera estos campos para construir metadatos de ChromaDB.

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from scrapper.semantic.normalizer import content_hash


FuenteTipo = Literal["html", "pdf"]
DocumentType = Literal["guia_docente", "normativa", "plazo_interes"]


@dataclass(slots=True)
class GuiaDocenteMeta:
    # Ficha ligera detectada en el listado de guias antes de descargar la guia.
    # Incluye URLs posibles y datos academicos de la fila catalogo.
    titulacion_nombre: str
    tipo_titulacion: str | None
    curso_academico: str
    curso_bloque: str | None
    codigo_asignatura: str
    nombre_asignatura: str
    creditos: str | None
    cuatrimestre: str | None
    caracter: str | None
    html_url: str | None = None
    pdf_url: str | None = None
    listado_url: str | None = None
    metadata_json: dict[str, Any] = field(default_factory=dict)

    def stable_key(self) -> tuple[str, str, str]:
        # Identidad logica para evitar repetir la misma guia dentro de un curso.
        return (self.curso_academico, self.titulacion_nombre, self.codigo_asignatura)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class SemanticDocument:
    # Documento generico para todo el corpus semantico: guias, normativa y plazos.
    # Permite que chunking trate fuentes distintas con un contrato comun.
    document_id: str
    document_type: DocumentType
    title: str
    source_url: str
    source_page_url: str | None
    fuente_tipo: FuenteTipo
    text: str
    sections: dict[str, str] = field(default_factory=dict)
    metadata_json: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def guia_to_semantic_document(documento: GuiaDocenteDocumento) -> SemanticDocument:
    # Unifica las guias docentes con el formato generico usado por normativa y plazos.
    academic = {
        "curso_academico": documento.curso_academico,
        "titulacion_nombre": documento.titulacion_nombre,
        "tipo_titulacion": documento.tipo_titulacion,
        "curso_bloque": documento.curso_bloque,
        "codigo_asignatura": documento.codigo_asignatura,
        "nombre_asignatura": documento.nombre_asignatura,
        "creditos": documento.creditos,
        "cuatrimestre": documento.cuatrimestre,
        "caracter": documento.caracter,
    }
    metadata = dict(documento.metadata_json or {})
    metadata["academic"] = {**academic, **dict(metadata.get("academic") or {})}
    source_page_url = metadata.get("html_url") or metadata.get("listado_url")
    return SemanticDocument(
        document_id=content_hash(
            documento.curso_academico,
            documento.titulacion_nombre,
            documento.codigo_asignatura,
            documento.source_url,
        ),
        document_type="guia_docente",
        title=documento.titulo_documento,
        source_url=documento.source_url,
        source_page_url=str(source_page_url) if source_page_url else None,
        fuente_tipo=documento.fuente_tipo,
        text=documento.texto_completo_limpio,
        sections=dict(documento.secciones or {}),
        metadata_json=metadata,
    )


@dataclass(slots=True)
class GuiaDocenteDocumento:
    # Documento completo de una guia docente ya parseada, con texto limpio,
    # secciones y metadatos academicos listos para exportar a JSONL.
    titulacion_nombre: str
    tipo_titulacion: str | None
    curso_academico: str
    curso_bloque: str | None
    codigo_asignatura: str
    nombre_asignatura: str
    creditos: str | None
    cuatrimestre: str | None
    caracter: str | None
    fuente_tipo: FuenteTipo
    source_url: str
    titulo_documento: str
    texto_completo_limpio: str
    secciones: dict[str, str] = field(default_factory=dict)
    metadata_json: dict[str, Any] = field(default_factory=dict)

    def stable_key(self) -> tuple[str, str, str]:
        # Mismo criterio que GuiaDocenteMeta para reanudacion y deduplicacion.
        return (self.curso_academico, self.titulacion_nombre, self.codigo_asignatura)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

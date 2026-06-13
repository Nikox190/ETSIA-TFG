from __future__ import annotations

# Parser PDF de guias docentes individuales.
# Delega la extraccion de texto y devuelve el modelo comun de guia.
# Se usa como fallback cuando HTML no existe o falla, manteniendo los mismos
# metadatos academicos detectados previamente en el listado.

from scrapper.semantic.models import GuiaDocenteDocumento, GuiaDocenteMeta
from scrapper.semantic.normalizer import clean_text, content_hash
from scrapper.semantic.pdf_utils import extract_pdf_text, split_pdf_sections


def parse_guia_pdf(pdf_bytes: bytes, meta: GuiaDocenteMeta, source_url: str) -> GuiaDocenteDocumento:
    # La limpieza y segmentacion se hace despues de extraer texto bruto del PDF.
    text = clean_text(extract_pdf_text(pdf_bytes))
    if not text:
        raise ValueError(f"El PDF no contiene texto extraible: {source_url}")
    sections = split_pdf_sections(text)
    metadata = dict(meta.metadata_json)
    # El hash permite detectar si el contenido cambia aunque la URL sea igual.
    metadata.update(
        {
            "html_url": meta.html_url,
            "pdf_url": meta.pdf_url,
            "content_hash": content_hash(source_url, text),
            "parser": "pdf",
        }
    )
    return GuiaDocenteDocumento(
        titulacion_nombre=meta.titulacion_nombre,
        tipo_titulacion=meta.tipo_titulacion,
        curso_academico=meta.curso_academico,
        curso_bloque=meta.curso_bloque,
        codigo_asignatura=meta.codigo_asignatura,
        nombre_asignatura=meta.nombre_asignatura,
        creditos=meta.creditos,
        cuatrimestre=meta.cuatrimestre,
        caracter=meta.caracter,
        fuente_tipo="pdf",
        source_url=source_url,
        titulo_documento=f"Guia docente - {meta.codigo_asignatura} - {meta.nombre_asignatura}",
        texto_completo_limpio=text,
        secciones=sections,
        metadata_json=metadata,
    )

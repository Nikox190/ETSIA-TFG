# Scraper/parser de examenes XML de una titulacion.
# Normaliza convocatorias, fechas, aulas y metadatos de asignaturas.
# Produce el bloque `examenes_data` que luego tabular.loader convierte en tablas
# de asignaturas_lote, itinerarios y examenes.

import argparse
import json
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode
import xml.etree.ElementTree as ET

from scrapper.tabular.xml_utils import fetch_xml_url as fetch_url
from scrapper.tabular.xml_utils import to_int


BASE_URL = (
    "https://apppruebaetsi.uhu.es/simplesaml/app_gestion_cursos/C_examenes/xml/"
    "xml_document.php"
)

CONVOCATORIA_ALIASES = {
    "11": "Incidencias",
    "incidencias": "Incidencias",
    "primer cuatrimestre / primera convocatoria - incidencias": "Incidencias",
    "febrero / primera convocatoria": "Febrero / Primera convocatoria",
    "febrero / segunda convocatoria": "Febrero / Segunda convocatoria",
    "junio / primera convocatoria": "Junio / Primera convocatoria",
    "junio / segunda convocatoria": "Junio / Segunda convocatoria",
    "noviembre / convocatoria extraordinaria": "Noviembre / convocatoria extraordinaria",
    "diciembre/ convocatoria extraordinaria": "Diciembre/ convocatoria extraordinaria",
}


def to_float(value: str | None) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value.replace(",", "."))
    except ValueError:
        return None


def normalize_convocatoria_key(value: str) -> str:
    # Clave flexible para absorber diferencias de acentos, barras, guiones y espacios.
    normalized = unicodedata.normalize("NFKD", value)
    stripped = "".join(char for char in normalized if not unicodedata.combining(char))
    stripped = stripped.strip().lower()
    stripped = re.sub(r"\s*/\s*", " / ", stripped)
    stripped = re.sub(r"\s*-\s*", " - ", stripped)
    stripped = re.sub(r"\s+", " ", stripped)
    return stripped


def normalize_convocatoria(value: str | None) -> str | None:
    # Mantiene el texto original si no existe alias conocido.
    if value is None:
        return None
    stripped = value.strip()
    if not stripped:
        return None
    return CONVOCATORIA_ALIASES.get(normalize_convocatoria_key(stripped), stripped)


def parse_examenes_xml(xml_text: str) -> dict:
    # La salida separa el catalogo de itinerarios y la lista plana de examenes,
    # aunque el XML venga anidado por itinerario.
    root = ET.fromstring(xml_text)
    if root.tag != "Examenes":
        raise ValueError(f"XML inesperado. Root: {root.tag}")

    titulacion = root.find("Titulacion")
    if titulacion is None:
        raise ValueError("No se encontro nodo Titulacion en XML de examenes.")

    titulacion_info = {
        "id": titulacion.attrib.get("id"),
        "nombre": titulacion.attrib.get("nombre"),
        "itinerarios_total": to_int(titulacion.attrib.get("Itinerarios")),
    }

    itinerarios = []
    examenes = []
    # La fuente puede organizar examenes por itinerario o por un bloque comun.
    for iti in titulacion.findall("./Itinerario"):
        iti_id = iti.attrib.get("id")
        iti_nombre = iti.attrib.get("nombre")
        itinerarios.append(
            {
                "id": iti_id,
                "nombre": iti_nombre,
                "asignaturas_total": to_int(iti.attrib.get("Asignaturas")),
            }
        )

        for asig in iti.findall("./Asignatura"):
            # Cada asignatura se aplana con el itinerario al que pertenece para
            # facilitar la carga relacional posterior.
            examenes.append(
                {
                    "itinerario_id": iti_id,
                    "itinerario_nombre": iti_nombre,
                    "asignatura_codigo": asig.attrib.get("cod_asig"),
                    "asignatura_nombre": asig.attrib.get("nombre"),
                    "dia": to_int(asig.attrib.get("Dia")),
                    "mes": to_int(asig.attrib.get("Mes")),
                    "convocatoria": normalize_convocatoria(asig.attrib.get("Convocatoria")),
                    "tipo_examen": asig.attrib.get("Tipo"),
                    "hora": asig.attrib.get("Hora"),
                    "aula": asig.attrib.get("Aula"),
                    "curso": asig.attrib.get("Curso"),
                    "caracter": asig.attrib.get("Caracter"),
                    "creditos": to_float(asig.attrib.get("Creditos")),
                    "duracion": asig.attrib.get("duracion"),
                }
            )

    # Algunas titulaciones no usan nodos Itinerario y exponen Asignatura en Comunes.
    comunes = titulacion.find("./Comunes")
    if comunes is not None:
        # El loader espera un itinerario normalizado; aqui se etiqueta como COMUN.
        itinerarios.append(
            {
                "id": "COMUN",
                "nombre": "Comunes",
                "asignaturas_total": to_int(comunes.attrib.get("Asignaturas")),
            }
        )
        for asig in comunes.findall("./Asignatura"):
            examenes.append(
                {
                    "itinerario_id": "COMUN",
                    "itinerario_nombre": "Comunes",
                    "asignatura_codigo": asig.attrib.get("cod_asig"),
                    "asignatura_nombre": asig.attrib.get("nombre"),
                    "dia": to_int(asig.attrib.get("Dia")),
                    "mes": to_int(asig.attrib.get("Mes")),
                    "convocatoria": normalize_convocatoria(asig.attrib.get("Convocatoria")),
                    "tipo_examen": asig.attrib.get("Tipo"),
                    "hora": asig.attrib.get("Hora"),
                    "aula": asig.attrib.get("Aula"),
                    "curso": asig.attrib.get("Curso"),
                    "caracter": asig.attrib.get("Caracter"),
                    "creditos": to_float(asig.attrib.get("Creditos")),
                    "duracion": asig.attrib.get("duracion"),
                }
            )

    return {"titulacion": titulacion_info, "itinerarios": itinerarios, "examenes": examenes}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Scrapea examenes XML y lo convierte a JSON estructurado."
    )
    parser.add_argument("--tit", required=True, help="Parametro tit (ejemplo: G26).")
    parser.add_argument("--year", type=int, required=True, help="Parametro year.")
    parser.add_argument("--id-cal", type=int, required=True, help="Parametro id_cal.")
    parser.add_argument("--output", default=None, help="Ruta de salida JSON.")
    parser.add_argument("--insecure", action="store_true", help="Desactiva verificacion SSL.")
    parser.add_argument("--timeout", type=int, default=30, help="Timeout HTTP en segundos.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    params = {"tit": args.tit, "year": args.year, "id_cal": args.id_cal}
    source_url = f"{BASE_URL}?{urlencode(params)}"
    # Se envuelve el resultado con meta para que cada archivo sea auditable.
    xml_text = fetch_url(source_url, insecure=args.insecure, timeout=args.timeout)

    payload = {
        "meta": {
            "source_url": source_url,
            "scraped_at": datetime.now(timezone.utc).isoformat(),
            "params": params,
        },
        "examenes_data": parse_examenes_xml(xml_text),
    }

    output_path = (
        Path(args.output)
        if args.output
        else Path("data") / "raw" / f"examenes_{args.tit}_{args.year}_{args.id_cal}_structured.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"JSON guardado en: {output_path.resolve()}")


if __name__ == "__main__":
    main()

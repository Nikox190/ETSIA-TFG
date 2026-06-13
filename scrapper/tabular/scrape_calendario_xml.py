# Scraper/parser del calendario academico XML.
# Extrae cierres de actas, TFE, dias especiales y conteos por cuatrimestre.
# Genera el calendario global de un lote tabular; no se asocia a una titulacion
# concreta salvo en los dias especiales que la fuente marca por titulacion.

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode
import xml.etree.ElementTree as ET

from scrapper.tabular.xml_utils import fetch_xml_url as fetch_url
from scrapper.tabular.xml_utils import to_int


BASE_URL = (
    "https://apppruebaetsi.uhu.es/simplesaml/app_gestion_cursos/C_grado/xml/"
    "xml_calend_grado.php"
)


def parse_calendar_xml(xml_text: str) -> dict:
    # Se mantiene una estructura compacta y estable para que tabular.loader no
    # dependa del arbol XML original.
    root = ET.fromstring(xml_text)
    if root.tag != "Calendario":
        raise ValueError(f"XML inesperado. Root: {root.tag}")

    datos_cal = root.find("Datos_cal")
    fecha_jc = root.find("fecha_jc")

    cierre_actas = []
    # Fechas limite de cierre de actas por convocatoria.
    for node in root.findall("./Actas/fecha_Cierre_actas"):
        cierre_actas.append(
            {
                "convocatoria": node.attrib.get("Convocatoria"),
                "fecha_cierre": node.attrib.get("Fecha"),
            }
        )

    tfe_plazos = []
    # Plazos de defensa de trabajos fin de estudios por convocatoria.
    for defensa in root.findall("./TFE/plazos_defensa"):
        convocatoria = to_int(defensa.attrib.get("convocatoria"))
        for plazo in defensa.findall("./plazos"):
            tfe_plazos.append(
                {
                    "convocatoria": convocatoria,
                    "orden": to_int(plazo.attrib.get("orden")),
                    "fecha_ini": plazo.attrib.get("fecha_ini"),
                    "fecha_fin": plazo.attrib.get("fecha_fin"),
                }
            )

    dias_titulacion = []
    for node in root.findall("./DiaTitulacion/titulacion"):
        dias_titulacion.append(
            {"titulacion": node.attrib.get("tit"), "fecha": node.attrib.get("fecha")}
        )

    dias = []
    # Dias del calendario con codigos institucionales de estado/comportamiento.
    for mes in root.findall("./mes"):
        mes_id = mes.attrib.get("id")
        for dia in mes.findall("./Dia"):
            dias.append(
                {
                    "mes_id": mes_id,
                    "dia_semana_tipo": dia.attrib.get("Tipo"),
                    "dia_num": to_int(dia.attrib.get("num")),
                    "estado": to_int(dia.attrib.get("Estado")),
                    "como": to_int(dia.attrib.get("Como")),
                }
            )

    num_dias = []
    for node in root.findall("./num_dias/dia_num"):
        num_dias.append(
            {
                "cuatrimestre": to_int(node.attrib.get("cuatrimestre")),
                "tipo_dia": node.attrib.get("tipo"),
                "num": to_int(node.attrib.get("num")),
            }
        )

    return {
        "datos_cal": {
            "titulo": datos_cal.attrib.get("Titulo") if datos_cal is not None else None,
            "subtitulo": datos_cal.attrib.get("Subtitulo") if datos_cal is not None else None,
            "centro": datos_cal.attrib.get("centro") if datos_cal is not None else None,
        },
        "fecha_jc": fecha_jc.attrib.get("Fecha") if fecha_jc is not None else None,
        "cierre_actas": cierre_actas,
        "tfe_plazos": tfe_plazos,
        "dias_titulacion": dias_titulacion,
        "dias": dias,
        "num_dias": num_dias,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Scrapea calendario XML y lo convierte a JSON estructurado."
    )
    parser.add_argument("--year", type=int, required=True, help="Parametro year.")
    parser.add_argument("--id", type=int, required=True, help="Parametro id.")
    parser.add_argument("--output", default=None, help="Ruta de salida JSON.")
    parser.add_argument("--insecure", action="store_true", help="Desactiva verificacion SSL.")
    parser.add_argument("--timeout", type=int, default=30, help="Timeout HTTP en segundos.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source_url = f"{BASE_URL}?{urlencode({'year': args.year, 'id': args.id})}"
    # Igual que el resto de scrapers tabulares, el payload guarda meta + datos.
    xml_text = fetch_url(source_url, insecure=args.insecure, timeout=args.timeout)

    payload = {
        "meta": {
            "source_url": source_url,
            "scraped_at": datetime.now(timezone.utc).isoformat(),
            "params": {"year": args.year, "id": args.id},
        },
        "calendario": parse_calendar_xml(xml_text),
    }

    output_path = (
        Path(args.output)
        if args.output
        else Path("data") / "raw" / f"calendario_{args.year}_{args.id}_structured.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"JSON guardado en: {output_path.resolve()}")


if __name__ == "__main__":
    main()

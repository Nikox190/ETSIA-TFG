# Scraper/parser de horarios XML de una titulacion y cuatrimestre.
# Convierte slots horarios institucionales a horas legibles y JSON estructurado.
# Puede ejecutarse de forma aislada para depurar un endpoint o ser llamado por
# scrape_all_titulaciones.py al construir un lote completo.

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode
import xml.etree.ElementTree as ET

from scrapper.tabular.xml_utils import fetch_xml_url as fetch_url
from scrapper.tabular.xml_utils import to_int


BASE_URL = (
    "https://apppruebaetsi.uhu.es/simplesaml/app_gestion_cursos/Teoria/xml/"
    "plantilla_xml_horarios_2.php"
)

BASE_MINUTOS = 8 * 60 + 30
SLOT_MIN = 30
DIAS = {
    0: "Lunes",
    1: "Martes",
    2: "Miércoles",
    3: "Jueves",
    4: "Viernes",
}


def slot_a_hora_inicio(slot_inicio: int) -> str:
    # Los slots empiezan en 1; el inicio del slot 1 son las 08:30.
    total_min = BASE_MINUTOS + (slot_inicio - 1) * SLOT_MIN
    h, m = divmod(total_min, 60)
    return f"{h:02d}:{m:02d}"


def slot_a_hora_fin(slot_fin: int) -> str:
    # La hora fin se calcula al terminar el ultimo slot incluido.
    total_min = BASE_MINUTOS + slot_fin * SLOT_MIN
    h, m = divmod(total_min, 60)
    return f"{h:02d}:{m:02d}"


def slots_a_duracion_min(slot_inicio: int, slot_fin: int) -> int:
    return (slot_fin - slot_inicio + 1) * SLOT_MIN


def parse_horarios_xml(xml_text: str) -> dict:
    # Devuelve una estructura estable para el loader: titulacion, itinerarios,
    # aulas agregadas y asignaturas con sus slots horarios.
    root = ET.fromstring(xml_text)
    if root.tag != "Horario":
        raise ValueError(f"XML inesperado. Root: {root.tag}")

    tit = root.find("Titulacion")
    if tit is None:
        raise ValueError("No se encontro nodo Titulacion en XML de horarios.")

    centro_node = tit.find("centro")
    notas_node = tit.find("Notas")

    itinerarios = []
    for iti in tit.findall("./itinerario"):
        itinerarios.append({"id": iti.attrib.get("id"), "nombre": iti.attrib.get("nombre")})

    aulas_gr = []
    # Aulas_gr define aulas por curso/cuatrimestre/turno a nivel agregado.
    for node in tit.findall("./Aulas_gr"):
        aulas_gr.append(
            {
                "titulacion": node.attrib.get("Titulacion"),
                "curso": node.attrib.get("Curso"),
                "cuatrimestre": node.attrib.get("Cuatrimestre"),
                "turno": node.attrib.get("Turno"),
                "aula": node.attrib.get("Aula"),
                "tipo_origen": "Aulas_gr",
            }
        )

    aulas_gr_tit = []
    # Aulas_gr_tit define aulas agregadas por itinerario.
    for node in tit.findall("./Aulas_gr_tit"):
        aulas_gr_tit.append(
            {
                "titulacion": node.attrib.get("Titulacion"),
                "curso": node.attrib.get("Curso"),
                "cuatrimestre": node.attrib.get("Cuatrimestre"),
                "itinerario": node.attrib.get("Itinerario"),
                "aula": node.attrib.get("Aula"),
                "tipo_origen": "Aulas_gr_tit",
            }
        )

    asignaturas = []
    for asig in tit.findall("./Asignatura"):
        horarios = []
        # La fuente expresa las horas como slots de 30 minutos desde las 08:30.
        for h in asig.findall("./Horario_t"):
            dia_num = to_int(h.attrib.get("dia"))
            hora_i_slot = to_int(h.attrib.get("hora_i"))
            hora_f_slot = to_int(h.attrib.get("hora_f"))
            hora_inicio = (
                slot_a_hora_inicio(hora_i_slot) if isinstance(hora_i_slot, int) else None
            )
            hora_fin = slot_a_hora_fin(hora_f_slot) if isinstance(hora_f_slot, int) else None
            duracion_min = (
                slots_a_duracion_min(hora_i_slot, hora_f_slot)
                if isinstance(hora_i_slot, int) and isinstance(hora_f_slot, int)
                else None
            )
            horarios.append(
                {
                    "aula": h.attrib.get("Aula"),
                    "semanas": h.attrib.get("Semanas"),
                    "dia_num": dia_num,
                    "dia": DIAS.get(dia_num),
                    "hora_inicio": hora_inicio,
                    "hora_fin": hora_fin,
                    "duracion_min": duracion_min,
                    "turno": h.attrib.get("Turno"),
                    "cuatrimestre": to_int(h.attrib.get("cuatrimestre")),
                }
            )

        asignaturas.append(
            {
                "codigo": asig.attrib.get("codigo"),
                "nombre": asig.attrib.get("nombre"),
                "titulacion": asig.attrib.get("titulacion"),
                "itinerario": asig.attrib.get("itinerario"),
                "curso": asig.attrib.get("curso"),
                "nombre_ingles": asig.attrib.get("nombreingles"),
                "tipo": asig.attrib.get("tipo"),
                "horarios": horarios,
            }
        )

    return {
        "titulacion": {
            "id": tit.attrib.get("id"),
            "curso_academico": tit.attrib.get("year"),
            "nombre": tit.attrib.get("nombre"),
            "centro": centro_node.attrib.get("id") if centro_node is not None else None,
            "notas": notas_node.attrib.get("Notas") if notas_node is not None else None,
        },
        "itinerarios": itinerarios,
        "aulas_gr": aulas_gr,
        "aulas_gr_tit": aulas_gr_tit,
        "asignaturas": asignaturas,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Scrapea horarios XML y lo convierte a JSON estructurado."
    )
    parser.add_argument("--tit", required=True, help="Parametro tit (ejemplo: G26).")
    parser.add_argument("--year", type=int, required=True, help="Parametro year (ejemplo: 2025).")
    parser.add_argument("--cuatr", type=int, required=True, help="Parametro cuatr (1 o 2).")
    parser.add_argument("--output", default=None, help="Ruta de salida JSON.")
    parser.add_argument("--insecure", action="store_true", help="Desactiva verificacion SSL.")
    parser.add_argument("--timeout", type=int, default=30, help="Timeout HTTP en segundos.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    params = {"tit": args.tit, "year": args.year, "cuatr": args.cuatr}
    source_url = f"{BASE_URL}?{urlencode(params)}"
    # La salida conserva `meta` con URL y parametros para trazabilidad de carga.
    xml_text = fetch_url(source_url, insecure=args.insecure, timeout=args.timeout)

    payload = {
        "meta": {
            "source_url": source_url,
            "scraped_at": datetime.now(timezone.utc).isoformat(),
            "params": params,
        },
        "horarios_data": parse_horarios_xml(xml_text),
    }

    output_path = (
        Path(args.output)
        if args.output
        else Path("data") / "raw" / f"horarios_{args.tit}_{args.year}_c{args.cuatr}_structured.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"JSON guardado en: {output_path.resolve()}")


if __name__ == "__main__":
    main()

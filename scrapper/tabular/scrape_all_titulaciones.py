# Scrapea un lote tabular completo: calendario, examenes y horarios
# para todas las titulaciones configuradas.
# Es el generador principal de data/raw/lote_*: crea summary.json, metadata por
# titulacion y JSON estructurados que tabular.loader espera para cargar MySQL.

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

try:
    # Permite ejecutar el script tanto como modulo (-m) como archivo suelto.
    from scrapper.tabular.scrape_calendario_xml import fetch_url as fetch_calendario_url
    from scrapper.tabular.scrape_calendario_xml import parse_calendar_xml
    from scrapper.tabular.scrape_examenes_xml import fetch_url as fetch_examenes_url
    from scrapper.tabular.scrape_examenes_xml import parse_examenes_xml
    from scrapper.tabular.scrape_horarios_xml import fetch_url as fetch_horarios_url
    from scrapper.tabular.scrape_horarios_xml import parse_horarios_xml
except ModuleNotFoundError:
    from scrape_calendario_xml import fetch_url as fetch_calendario_url
    from scrape_calendario_xml import parse_calendar_xml
    from scrape_examenes_xml import fetch_url as fetch_examenes_url
    from scrape_examenes_xml import parse_examenes_xml
    from scrape_horarios_xml import fetch_url as fetch_horarios_url
    from scrape_horarios_xml import parse_horarios_xml


TITULACIONES = [
    {"codigo": "G25", "nombre": "Grado en Ingeniería Mecánica"},
    {"codigo": "G26", "nombre": "Grado en Ingeniería Informática"},
    {"codigo": "G27", "nombre": "Grado en Ingeniería Forestal y del Medio Natural"},
    {"codigo": "G28", "nombre": "Grado en Ingeniería Eléctrica"},
    {"codigo": "G29", "nombre": "Grado en Ingeniería Electrónica Industrial"},
    {
        "codigo": "G30",
        "nombre": "Grado de Ingeniería en Explotación de Minas y Recursos Energéticos",
    },
    {"codigo": "G31", "nombre": "Grado en Ingeniería Química Industrial"},
    {"codigo": "G32", "nombre": "Grado en Ingeniería Agrícola"},
    {"codigo": "184", "nombre": "Grado en Ingeniería Minera"},
    {"codigo": "185", "nombre": "Grado en Energias Renovables y Tecnologías del Hidrógeno"},
    {"codigo": "H97", "nombre": "Doble Grado en Ingeniería Industrial e Ingeniería Mecánica"},
    {
        "codigo": "186",
        "nombre": "Doble Grado en Ingeniería Eléctrica e ingeniería de Energías Renovables y Tecnología del Hidrógeno",
    },
    {
        "codigo": "G58",
        "nombre": "Doble Grado en Ingeniería Mecánica y Grado de Ingeniería en Explotación de Minas y Recursos Energéticos",
    },
    {"codigo": "187", "nombre": "Doble Grado en Ingeniería Minera e Ingeniería Mecánica"},
]


CALENDARIO_BASE_URL = (
    "https://apppruebaetsi.uhu.es/simplesaml/app_gestion_cursos/C_grado/xml/"
    "xml_calend_grado.php"
)
EXAMENES_BASE_URL = (
    "https://apppruebaetsi.uhu.es/simplesaml/app_gestion_cursos/C_examenes/xml/"
    "xml_document.php"
)
HORARIOS_BASE_URL = (
    "https://apppruebaetsi.uhu.es/simplesaml/app_gestion_cursos/Teoria/xml/"
    "plantilla_xml_horarios_2.php"
)


def titulacion_folder_name(folder_code: str) -> str:
    return folder_code


def parse_cuatrs(raw: str) -> list[int]:
    # La CLI acepta "1,2" para decidir que cuatrimestres de horarios descargar.
    values = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        values.append(int(part))
    if not values:
        raise ValueError("Debes indicar al menos un cuatrimestre en --cuatrs.")
    return values


def dump_json(path: Path, payload: dict) -> None:
    # Todas las salidas se escriben UTF-8 y con indentacion para inspeccion manual.
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Scrapea calendario, examenes y horarios para todas las titulaciones "
            "de la lista y guarda JSON estructurado por carpetas en data/raw."
        )
    )
    parser.add_argument("--year-cal", type=int, required=True, help="Parametro year para calendario.")
    parser.add_argument("--year-exam", type=int, required=True, help="Parametro year para examenes.")
    parser.add_argument("--id-cal", type=int, required=True, help="Parametro id_cal/id del calendario.")
    parser.add_argument(
        "--cuatrs",
        default="1,2",
        help="Cuatrimestres de horarios separados por coma (ejemplo: 1,2).",
    )
    parser.add_argument(
        "--output-root",
        default="data/raw",
        help="Carpeta base de salida.",
    )
    parser.add_argument("--insecure", action="store_true", help="Desactiva verificacion SSL.")
    parser.add_argument("--timeout", type=int, default=30, help="Timeout HTTP en segundos.")
    parser.add_argument(
        "--max-titulaciones",
        type=int,
        default=None,
        help="Limita cuantas titulaciones procesar (util para pruebas).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cuatrs = parse_cuatrs(args.cuatrs)
    # El nombre del lote incluye timestamp UTC para ordenar capturas y evitar colisiones.
    scraped_at = datetime.now(timezone.utc).isoformat()
    lote = datetime.now(timezone.utc).strftime("lote_%Y%m%d_%H%M%S")
    root = Path(args.output_root) / lote

    titulaciones = TITULACIONES[: args.max_titulaciones] if args.max_titulaciones else TITULACIONES

    summary = {
        "scraped_at": scraped_at,
        "lote": lote,
        "params": {
            "year_cal": args.year_cal,
            "year_exam": args.year_exam,
            "id_cal": args.id_cal,
            "cuatrs": cuatrs,
            "insecure": args.insecure,
            "timeout": args.timeout,
        },
        "totales": {
            "titulaciones_solicitadas": len(titulaciones),
            "titulaciones_ok": 0,
            "titulaciones_con_error": 0,
            "archivos_generados": 0,
        },
        "errores": [],
    }

    # Calendario global del lote
    # El calendario se descarga una sola vez por lote porque no depende de una titulacion concreta.
    calendario_url = f"{CALENDARIO_BASE_URL}?year={args.year_cal}&id={args.id_cal}"
    calendario_xml = fetch_calendario_url(calendario_url, insecure=args.insecure, timeout=args.timeout)
    calendario_payload = {
        "meta": {
            "source_url": calendario_url,
            "scraped_at": scraped_at,
            "params": {"year": args.year_cal, "id": args.id_cal},
            "lote": lote,
        },
        "calendario": parse_calendar_xml(calendario_xml),
    }
    calendario_path = root / "calendario" / f"calendario_{args.year_cal}_{args.id_cal}_structured.json"
    dump_json(calendario_path, calendario_payload)
    summary["totales"]["archivos_generados"] += 1

    seen_codes: dict[str, int] = {}

    for tit in titulaciones:
        # Se permite repetir codigos generando carpetas con sufijo estable.
        code = tit["codigo"]
        name = tit["nombre"]
        seen_codes[code] = seen_codes.get(code, 0) + 1
        suffix = seen_codes[code]
        folder_code = code if suffix == 1 else f"{code}__{suffix}"
        folder_name = titulacion_folder_name(folder_code)
        tit_root = root / "titulaciones" / folder_name

        dump_json(
            tit_root / "metadata.json",
            {"codigo": code, "nombre": name, "folder_code": folder_code, "lote": lote},
        )
        summary["totales"]["archivos_generados"] += 1

        had_error = False

        try:
            # Examenes usa year_exam e id_cal; se guarda separado de horarios
            # para mantener trazabilidad de cada endpoint.
            examenes_url = (
                f"{EXAMENES_BASE_URL}?tit={code}&year={args.year_exam}&id_cal={args.id_cal}"
            )
            examenes_xml = fetch_examenes_url(
                examenes_url, insecure=args.insecure, timeout=args.timeout
            )
            examenes_payload = {
                "meta": {
                    "source_url": examenes_url,
                    "scraped_at": scraped_at,
                    "params": {"tit": code, "year": args.year_exam, "id_cal": args.id_cal},
                    "titulacion_nombre_input": name,
                    "lote": lote,
                },
                "examenes_data": parse_examenes_xml(examenes_xml),
            }
            dump_json(
                tit_root / "examenes" / f"examenes_{code}_{args.year_exam}_{args.id_cal}_structured.json",
                examenes_payload,
            )
            summary["totales"]["archivos_generados"] += 1
        except Exception as exc:  # noqa: BLE001
            had_error = True
            summary["errores"].append(
                {"codigo": code, "nombre": name, "endpoint": "examenes", "error": str(exc)}
            )

        for cuatr in cuatrs:
            try:
                # Horarios se descargan por cuatrimestre, de ahi un archivo por c1/c2.
                horarios_url = (
                    f"{HORARIOS_BASE_URL}?tit={code}&year={args.year_cal}&cuatr={cuatr}"
                )
                horarios_xml = fetch_horarios_url(
                    horarios_url, insecure=args.insecure, timeout=args.timeout
                )
                horarios_payload = {
                    "meta": {
                        "source_url": horarios_url,
                        "scraped_at": scraped_at,
                        "params": {"tit": code, "year": args.year_cal, "cuatr": cuatr},
                        "titulacion_nombre_input": name,
                        "lote": lote,
                    },
                    "horarios_data": parse_horarios_xml(horarios_xml),
                }
                dump_json(
                    tit_root / "horarios" / f"horarios_{code}_{args.year_cal}_c{cuatr}_structured.json",
                    horarios_payload,
                )
                summary["totales"]["archivos_generados"] += 1
            except Exception as exc:  # noqa: BLE001
                had_error = True
                summary["errores"].append(
                    {
                        "codigo": code,
                        "nombre": name,
                        "endpoint": f"horarios_c{cuatr}",
                        "error": str(exc),
                    }
                )

        if had_error:
            # Un error en examenes u horarios marca la titulacion como incompleta
            # aunque se hayan generado otros archivos de esa misma titulacion.
            summary["totales"]["titulaciones_con_error"] += 1
        else:
            summary["totales"]["titulaciones_ok"] += 1

    dump_json(root / "summary.json", summary)
    print(f"Lote generado en: {root.resolve()}")
    print(json.dumps(summary["totales"], ensure_ascii=False))


if __name__ == "__main__":
    main()

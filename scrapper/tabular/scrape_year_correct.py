"""
Script de scrapeo con parámetros correctos encontrados manualmente.
Usa los valores de id_cal correctos para cada titulación.
"""

import argparse
# Variante historica del scraper tabular con equivalencias numericas manuales.
# Genera lotes JSON compatibles con tabular.loader.
# Mantiene una tabla fija de parametros descubiertos para cursos antiguos,
# donde los endpoints XML no siempre aceptan los codigos publicos G25/G26/etc.
import json
from datetime import datetime, timezone
from pathlib import Path
import sys

try:
    # Soporta ejecucion como modulo del paquete o como script desde esta carpeta.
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


# Mapeo de códigos numéricos de titulaciones
TITULACIONES_NUMERICO = {
    "G25": 7,      # Grado en Ingeniería Mecánica
    "G26": 8,      # Grado en Ingeniería Informática
    "G27": 9,      # Grado en Ingeniería Forestal y del Medio Natural
    "G28": 10,     # Grado en Ingeniería Eléctrica
    "G29": 11,     # Grado en Ingeniería Electrónica Industrial
    "G30": 12,     # Grado de Ingeniería en Explotación de Minas y Recursos Energéticos
    "G31": 13,     # Grado en Ingeniería Química Industrial
    "G32": 14,     # Grado en Ingeniería Agrícola
    "184": 1,      # Grado en Ingeniería Minera
    "185": 2,      # Grado en Energías Renovables y Tecnologías del Hidrógeno
    "H97": 4,      # Doble Grado en Ingeniería Industrial e Ingeniería Mecánica
    "186": 5,      # Doble Grado en Ingeniería Eléctrica e ingeniería de Energías Renovables
    "G58": 6,      # Doble Grado en Ingeniería Mecánica
    "187": 3,      # Doble Grado en Ingeniería Minera e Ingeniería Mecánica
}

# Parámetros correctos encontrados (id_cal por titulación y año)
PARAMS_CORRECTOS = {
    2019: {"id_cal": 13, "calendario": 13},
    2020: {"id_cal": 13, "calendario": 13},
    2021: {"id_cal": 13, "calendario": 13},
    2022: {"id_cal": 13, "calendario": 13},
    2023: {"id_cal": 13, "calendario": 13},
    2024: {"id_cal": 13, "calendario": 13},
    2025: {"id_cal": 13, "calendario": 13},
}

TITULACIONES = [
    {"codigo": "G25", "nombre": "Grado en Ingeniería Mecánica"},
    {"codigo": "G26", "nombre": "Grado en Ingeniería Informática"},
    {"codigo": "G27", "nombre": "Grado en Ingeniería Forestal y del Medio Natural"},
    {"codigo": "G28", "nombre": "Grado en Ingeniería Eléctrica"},
    {"codigo": "G29", "nombre": "Grado en Ingeniería Electrónica Industrial"},
    {"codigo": "G30", "nombre": "Grado de Ingeniería en Explotación de Minas y Recursos Energéticos"},
    {"codigo": "G31", "nombre": "Grado en Ingeniería Química Industrial"},
    {"codigo": "G32", "nombre": "Grado en Ingeniería Agrícola"},
    {"codigo": "184", "nombre": "Grado en Ingeniería Minera"},
    {"codigo": "185", "nombre": "Grado en Energías Renovables y Tecnologías del Hidrógeno"},
    {"codigo": "H97", "nombre": "Doble Grado en Ingeniería Industrial e Ingeniería Mecánica"},
    {"codigo": "186", "nombre": "Doble Grado en Ingeniería Eléctrica e ingeniería de Energías Renovables"},
    {"codigo": "G58", "nombre": "Doble Grado en Ingeniería Mecánica"},
    {"codigo": "187", "nombre": "Doble Grado en Ingeniería Minera e Ingeniería Mecánica"},
]

CALENDARIO_BASE_URL = "https://apppruebaetsi.uhu.es/simplesaml/app_gestion_cursos/C_grado/xml/xml_calend_grado.php"
EXAMENES_BASE_URL = "https://apppruebaetsi.uhu.es/simplesaml/app_gestion_cursos/C_examenes/xml/xml_document.php"
HORARIOS_BASE_URL = "https://apppruebaetsi.uhu.es/simplesaml/app_gestion_cursos/Teoria/xml/plantilla_xml_horarios_2.php"


def titulacion_folder_name(folder_code: str) -> str:
    return folder_code


def dump_json(path: Path, payload: dict) -> None:
    # Misma forma de salida que scrape_all_titulaciones.py: JSON legible y UTF-8.
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def scrape_year(year: int, output_root: str = "data/raw", insecure: bool = True, timeout: int = 30) -> None:
    """Scrape un año completo con parámetros correctos"""
    
    # La ejecucion se aborta si el curso no esta en la tabla manual; no intenta
    # inferir parametros porque este script se usa precisamente con valores validados.
    params = PARAMS_CORRECTOS.get(year)
    if params is None:
        print(f"ERROR: No hay parámetros configurados para el año {year}")
        return
    
    id_cal = params["id_cal"]
    id_cal_calendario = params["calendario"]
    
    scraped_at = datetime.now(timezone.utc).isoformat()
    lote = datetime.now(timezone.utc).strftime("lote_%Y%m%d_%H%M%S")
    root = Path(output_root) / lote

    # summary.json permite saber con que parametros se genero cada lote historico.
    summary = {
        "scraped_at": scraped_at,
        "lote": lote,
        "año": year,
        "params": {
            "year_cal": year,
            "year_exam": year,
            "id_cal": id_cal,
            "cuatrs": [1, 2],
            "insecure": insecure,
            "timeout": timeout,
            "nota": "Parametros corregidos manualmente"
        },
        "totales": {
            "titulaciones_solicitadas": len(TITULACIONES),
            "titulaciones_ok": 0,
            "titulaciones_con_error": 0,
            "archivos_generados": 0,
        },
        "errores": [],
    }

    # Calendario global
    print(f"[{year}] Descargando calendario...")
    try:
        # El calendario usa su propio id validado, que puede no coincidir con el
        # id_cal usado por examenes y horarios.
        calendario_url = f"{CALENDARIO_BASE_URL}?year={year}&id={id_cal_calendario}"
        calendario_xml = fetch_calendario_url(calendario_url, insecure=insecure, timeout=timeout)
        calendario_payload = {
            "meta": {
                "source_url": calendario_url,
                "scraped_at": scraped_at,
                "params": {"year": year, "id": id_cal_calendario},
                "lote": lote,
            },
            "calendario": parse_calendar_xml(calendario_xml),
        }
        calendario_path = root / "calendario" / f"calendario_{year}_{id_cal_calendario}_structured.json"
        dump_json(calendario_path, calendario_payload)
        summary["totales"]["archivos_generados"] += 1
        print(f"  ✓ Calendario descargado")
    except Exception as e:
        print(f"  ✗ Error descargando calendario: {e}")
        summary["errores"].append(f"calendario: {str(e)}")

    # Titulaciones
    print(f"[{year}] Descargando {len(TITULACIONES)} titulaciones...")
    seen_codes = {}

    for tit in TITULACIONES:
        # Este script usa la tabla manual de equivalencias a codigos numericos.
        code = tit["codigo"]
        name = tit["nombre"]
        tit_num = TITULACIONES_NUMERICO.get(code)
        
        if tit_num is None:
            print(f"  ✗ {code}: No se conoce el código numérico")
            summary["totales"]["titulaciones_con_error"] += 1
            continue

        seen_codes[code] = seen_codes.get(code, 0) + 1
        suffix = seen_codes[code]
        # Si apareciera un codigo repetido, el sufijo evita pisar carpetas del lote.
        folder_code = code if suffix == 1 else f"{code}__{suffix}"
        folder_name = titulacion_folder_name(folder_code)
        tit_root = root / "titulaciones" / folder_name

        dump_json(tit_root / "metadata.json", {"codigo": code, "nombre": name, "folder_code": folder_code, "lote": lote})
        summary["totales"]["archivos_generados"] += 1

        had_error = False

        # Exámenes
        try:
            # Para estos endpoints historicos se envia tit_num, pero se conserva
            # el codigo publico en el nombre del archivo para que el loader lo identifique.
            examenes_url = f"{EXAMENES_BASE_URL}?tit={tit_num}&year={year}&id_cal={id_cal}"
            examenes_xml = fetch_examenes_url(examenes_url, insecure=insecure, timeout=timeout)
            examenes_payload = {
                "meta": {
                    "source_url": examenes_url,
                    "scraped_at": scraped_at,
                    "params": {"tit": tit_num, "year": year, "id_cal": id_cal},
                    "titulacion_nombre_input": name,
                    "lote": lote,
                },
                "examenes_data": parse_examenes_xml(examenes_xml),
            }
            dump_json(tit_root / "examenes" / f"examenes_{code}_{year}_{id_cal}_structured.json", examenes_payload)
            summary["totales"]["archivos_generados"] += 1
        except Exception as e:
            print(f"  ✗ {code}: Error descargando exámenes: {str(e)[:100]}")
            summary["errores"].append(f"{code}_examenes: {str(e)[:100]}")
            had_error = True

        # Horarios (ambos cuatrimestres)
        for cuatri in [1, 2]:
            try:
                # Esta variante historica usa parametros id_cal/c en la URL de
                # horarios; el parser posterior normaliza el XML igual que en el flujo principal.
                horarios_url = f"{HORARIOS_BASE_URL}?tit={tit_num}&year={year}&id_cal={id_cal}&c={cuatri}"
                horarios_xml = fetch_horarios_url(horarios_url, insecure=insecure, timeout=timeout)
                horarios_payload = {
                    "meta": {
                        "source_url": horarios_url,
                        "scraped_at": scraped_at,
                        "params": {"tit": tit_num, "year": year, "id_cal": id_cal, "c": cuatri},
                        "titulacion_nombre_input": name,
                        "lote": lote,
                    },
                    "horarios_data": parse_horarios_xml(horarios_xml),
                }
                dump_json(tit_root / "horarios" / f"horarios_{code}_{year}_c{cuatri}_structured.json", horarios_payload)
                summary["totales"]["archivos_generados"] += 1
            except Exception as e:
                print(f"  ✗ {code} (c{cuatri}): Error descargando horarios: {str(e)[:100]}")
                summary["errores"].append(f"{code}_horarios_c{cuatri}: {str(e)[:100]}")
                had_error = True

        if not had_error:
            summary["totales"]["titulaciones_ok"] += 1
            print(f"  ✓ {code}: OK")
        else:
            summary["totales"]["titulaciones_con_error"] += 1

    # Guardar resumen
    # El resumen queda junto al lote para poder auditar errores parciales sin
    # revisar consola ni logs externos.
    dump_json(root / "summary.json", summary)

    print(f"\n{'='*80}")
    print(f"RESUMEN AÑO {year}")
    print(f"{'='*80}")
    print(f"Lote: {lote}")
    print(f"Titulaciones OK: {summary['totales']['titulaciones_ok']}/{summary['totales']['titulaciones_solicitadas']}")
    print(f"Archivos generados: {summary['totales']['archivos_generados']}")
    if summary["errores"]:
        print(f"Errores: {len(summary['errores'])}")
        for error in summary["errores"][:3]:
            print(f"  - {error}")


def main():
    parser = argparse.ArgumentParser(description="Scrape años académicos con parámetros correctos.")
    parser.add_argument("--year", type=int, required=True, help="Año a scrappear (ej: 2022)")
    parser.add_argument("--output-root", default="data/raw", help="Carpeta base de salida")
    parser.add_argument("--insecure", action="store_true", help="Desactiva verificacion SSL")
    parser.add_argument("--timeout", type=int, default=30, help="Timeout HTTP")
    
    args = parser.parse_args()
    scrape_year(args.year, args.output_root, args.insecure, args.timeout)


if __name__ == "__main__":
    main()

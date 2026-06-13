"""
Script para detectar qué parámetros funcionan para cada año académico.
Intenta diferentes combinaciones de year_cal, year_exam e id_cal.
"""

import argparse
# Herramienta exploratoria para probar combinaciones de curso/calendario.
# Sirve para descubrir parametros validos de las fuentes XML antiguas.
# Valida solo que el calendario responda con contenido suficiente; los valores
# encontrados se trasladan despues a los scrapers de lote.
from pathlib import Path

try:
    from scrapper.tabular.scrape_calendario_xml import fetch_url as fetch_calendario_url
except ModuleNotFoundError:
    from scrape_calendario_xml import fetch_url as fetch_calendario_url


CALENDARIO_BASE_URL = (
    "https://apppruebaetsi.uhu.es/simplesaml/app_gestion_cursos/C_grado/xml/"
    "xml_calend_grado.php"
)


def test_year_combination(
    year_cal: int,
    year_exam: int,
    id_cal: int,
    insecure: bool = True,
    timeout: int = 30,
) -> bool:
    """Intenta descargar calendario con estos parámetros. Retorna True si funciona."""
    try:
        # Se prueba el endpoint de calendario porque es rapido y comparte la
        # relacion year/id_cal que luego usan los lotes tabulares.
        url = f"{CALENDARIO_BASE_URL}?year={year_cal}&id={id_cal}"
        xml_content = fetch_calendario_url(url, insecure=insecure, timeout=timeout)
        # Si no lanza excepción y tiene contenido, asumimos que funcionó
        return bool(xml_content and len(xml_content) > 100)
    except Exception as e:
        print(f"  ❌ year_cal={year_cal}, year_exam={year_exam}, id_cal={id_cal}: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Detecta parámetros válidos para cada año académico"
    )
    parser.add_argument(
        "--start-year",
        type=int,
        default=2019,
        help="Año inicial (ej: 2019 para 2019/2020)",
    )
    parser.add_argument(
        "--end-year",
        type=int,
        default=2025,
        help="Año final (ej: 2025 para 2025/2026)",
    )
    parser.add_argument(
        "--id-cal-range",
        type=str,
        default="1",
        help="Rango de id_cal a probar (ej: 1,2,3 o 1-5)",
    )
    parser.add_argument("--insecure", action="store_true", help="Desactiva verificacion SSL.")
    parser.add_argument("--timeout", type=int, default=30, help="Timeout HTTP en segundos.")
    
    args = parser.parse_args()
    
    # Parsear id_cal range
    # Admite tanto rangos compactos ("1-5") como listas explicitas ("1,3,7").
    if "-" in args.id_cal_range:
        start, end = map(int, args.id_cal_range.split("-"))
        id_cals = list(range(start, end + 1))
    else:
        id_cals = list(map(int, args.id_cal_range.split(",")))
    
    print(f"Probando años académicos desde {args.start_year}/{args.start_year+1} hasta {args.end_year}/{args.end_year+1}")
    print(f"ID calendarios a probar: {id_cals}\n")
    
    valid_combinations = []
    
    for year in range(args.start_year, args.end_year + 1):
        print(f"\n🔍 Año {year}/{year+1}:")
        year_found = False
        
        for id_cal in id_cals:
            # En este script exploratorio basta con el primer id_cal que responde:
            # el usuario revisa la salida antes de fijarlo en la configuracion.
            if test_year_combination(
                year_cal=year,
                year_exam=year,
                id_cal=id_cal,
                insecure=args.insecure,
                timeout=args.timeout,
            ):
                print(f"  ✅ year_cal={year}, year_exam={year}, id_cal={id_cal}")
                valid_combinations.append((year, year, id_cal))
                year_found = True
                break  # Asumimos que el primer id_cal que funciona es el correcto
        
        if not year_found:
            print(f"  ⚠️  No se encontró id_cal válido para {year}/{year+1}")
    
    print("\n" + "="*60)
    print("RESUMEN - Combinaciones válidas encontradas:")
    print("="*60)
    for year_cal, year_exam, id_cal in valid_combinations:
        print(f"  Año {year_cal}/{year_exam}: --year-cal {year_cal} --year-exam {year_exam} --id-cal {id_cal}")
    
    if valid_combinations:
        print("\nPuedes usar estas combinaciones con scrape_all_titulaciones.py")


if __name__ == "__main__":
    main()

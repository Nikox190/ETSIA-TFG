"""
Script para encontrar los parámetros correctos (tit, id_cal) para cada año.
Prueba diferentes id_cal y muestra cuáles devuelven datos válidos.
"""

from urllib.request import Request, urlopen
# Herramienta exploratoria para localizar parametros id_cal validos por titulacion.
# No alimenta directamente el runtime RAG, pero ayuda a mantener scrapers tabulares.
# Recorre rangos de id_cal contra el endpoint de examenes y deja un JSON auxiliar
# con los valores que parecen devolver asignaturas reales.
import ssl
import xml.etree.ElementTree as ET
import json

BASE_URL = "https://apppruebaetsi.uhu.es/simplesaml/app_gestion_cursos/C_examenes/xml/xml_document.php"

# Mapeo de códigos numéricos de titulaciones
TITULACIONES_MAP = {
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
    "G58": 6,      # Doble Grado en Ingeniería Mecánica y Grado de Ingeniería en Explotación
    "187": 3,      # Doble Grado en Ingeniería Minera e Ingeniería Mecánica
}

def fetch_examenes(tit_code, year, id_cal, timeout=10):
    """Intenta descargar exámenes. Retorna (total_asignaturas, primer_asignatura_attrs)"""
    try:
        # Se prueban codigos numericos porque este endpoint historico no siempre
        # responde a los codigos publicos de titulacion.
        params = {"tit": tit_code, "year": year, "id_cal": id_cal}
        url = f"{BASE_URL}?tit={tit_code}&year={year}&id_cal={id_cal}"
        
        request = Request(
            url=url,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
        )
        context = ssl._create_unverified_context()
        with urlopen(request, timeout=timeout, context=context) as response:
            xml_bytes = response.read()
        
        # Eliminar BOM si existe
        if xml_bytes.startswith(b'\xef\xbb\xbf'):
            xml_bytes = xml_bytes[3:]
        
        xml_content = xml_bytes.decode("utf-8", errors="replace")
        root = ET.fromstring(xml_content)
        
        # Contar asignaturas en Comunes
        comunes = root.find(".//Comunes")
        if comunes is None:
            return 0, None
        
        asignaturas = comunes.findall("Asignatura")
        total = len(asignaturas)
        
        # Si hay asignaturas válidas (no solo "Aviso")
        for asig in asignaturas:
            if asig.attrib.get("cod_asig"):  # Si tiene código de asignatura
                return total, asig.attrib
        
        return total, None
        
    except Exception as e:
        return None, None


def find_params_for_year(tit_code, tit_nombre, year, id_cal_range=(1, 50)):
    """Busca los parámetros correctos para una titulación y año"""
    tit_num = TITULACIONES_MAP.get(tit_code)
    if tit_num is None:
        print(f"  [ERROR] No se conoce el código numérico para {tit_code}")
        return None
    
    print(f"\n  Probando {tit_nombre} ({tit_code}={tit_num}) para {year}...")
    
    for id_cal in range(id_cal_range[0], id_cal_range[1] + 1):
        # Un id_cal se considera candidato cuando devuelve una lista no vacia
        # con al menos una asignatura que tenga codigo real.
        total, first_asig = fetch_examenes(tit_num, year, id_cal)
        
        if total is None:
            continue
        
        if total > 1 or (total == 1 and first_asig is not None):
            print(f"    [OK] id_cal={id_cal}: {total} asignaturas")
            if first_asig and first_asig.get("cod_asig"):
                print(f"         Ej: {first_asig.get('nombre')} ({first_asig.get('Dia')}/{first_asig.get('Mes')})")
            return id_cal
    
    print(f"    [NO ENCONTRADO] Sin resultados válidos en rango {id_cal_range[0]}-{id_cal_range[1]}")
    return None


def main():
    print("="*100)
    print("BÚSQUEDA DE PARÁMETROS CORRECTOS POR AÑO")
    print("="*100)
    
    results = {}
    
    # Años a buscar
    years = list(range(2019, 2026))
    
    # Titulaciones principales
    # Se prueban pocas titulaciones representativas para encontrar patrones de id_cal
    # sin barrer todo el catalogo en cada ejecucion exploratoria.
    titulaciones = [
        ("G25", "Grado en Ingeniería Mecánica"),
        ("G26", "Grado en Ingeniería Informática"),
        ("184", "Grado en Ingeniería Minera"),
    ]
    
    for year in years:
        print(f"\n{'='*100}")
        print(f"AÑO {year}")
        print(f"{'='*100}")
        
        results[year] = {}
        
        for tit_code, tit_nombre in titulaciones:
            id_cal = find_params_for_year(tit_code, tit_nombre, year)
            results[year][tit_code] = id_cal
    
    print(f"\n{'='*100}")
    print("RESUMEN - PARÁMETROS ENCONTRADOS")
    print(f"{'='*100}\n")
    
    # Mostrar como tabla
    print("Año | G25 | G26 | 184 |")
    print("----|-----|-----|-----|")
    for year in years:
        row = [str(year)]
        for tit_code, _ in titulaciones:
            id_cal = results[year].get(tit_code)
            row.append(str(id_cal) if id_cal else "X")
        print(" | ".join(f"{v:>3}" for v in row))
    
    # Guardar en JSON
    # Este fichero puede usarse luego para actualizar PARAMS_CORRECTOS a mano.
    with open("parametros_correctos.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\nParametros guardados en: parametros_correctos.json")


if __name__ == "__main__":
    main()

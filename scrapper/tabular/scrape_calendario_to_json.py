# Conversor generico de calendario XML a JSON para inspeccion manual.
# Mantiene una representacion cercana al arbol XML original.
# A diferencia de scrape_calendario_xml.py, no normaliza el calendario para el
# loader: sirve para ver la forma cruda del endpoint cuando cambia la fuente.

import argparse
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
import ssl
from urllib.parse import urlencode
from urllib.request import Request, urlopen
import xml.etree.ElementTree as ET


BASE_URL = (
    "https://apppruebaetsi.uhu.es/simplesaml/app_gestion_cursos/C_grado/xml/"
    "xml_calend_grado.php"
)


def element_to_dict(element: ET.Element):
    # Conversion recursiva generica: conserva la jerarquia y agrupa etiquetas
    # repetidas en listas sin imponer un modelo de dominio concreto.
    children = list(element)
    if not children:
        text = (element.text or "").strip()
        return text if text else None

    grouped = defaultdict(list)
    for child in children:
        grouped[child.tag].append(element_to_dict(child))

    result = {}
    for tag, values in grouped.items():
        result[tag] = values[0] if len(values) == 1 else values

    text = (element.text or "").strip()
    if text:
        result["_text"] = text
    return result


def fetch_url(url: str, insecure: bool = False) -> str:
    # Descarga directa para uso exploratorio; este script no comparte xml_utils
    # porque mantiene su comportamiento original de prueba aislada.
    request = Request(
        url=url,
        headers={
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/124.0.0.0 Safari/537.36"
            )
        },
    )
    context = ssl._create_unverified_context() if insecure else None
    with urlopen(request, timeout=30, context=context) as response:
        return response.read().decode("utf-8", errors="replace")


def parse_xml_to_json(raw_text: str) -> dict:
    # Envuelve la raiz para que el JSON resultante mantenga el nombre del nodo XML.
    root = ET.fromstring(raw_text)
    return {root.tag: element_to_dict(root)}


def build_url(year: int, degree_id: int) -> str:
    # El endpoint espera year e id de calendario/titulacion como query string.
    query = urlencode({"year": year, "id": degree_id})
    return f"{BASE_URL}?{query}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Script de prueba: descarga calendario (XML) y lo guarda en JSON."
    )
    parser.add_argument("--year", type=int, default=2025, help="Curso/anyo del endpoint.")
    parser.add_argument("--id", type=int, default=51, help="ID de titulacion en el endpoint.")
    parser.add_argument(
        "--output",
        default=None,
        help="Ruta salida .json. Si no se indica, se genera en data/raw.",
    )
    parser.add_argument(
        "--insecure",
        action="store_true",
        help="Desactiva validacion SSL (solo para pruebas si el certificado falla).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source_url = build_url(args.year, args.id)
    scraped_at = datetime.now(timezone.utc).isoformat()
    raw_text = fetch_url(source_url, insecure=args.insecure)

    payload = {
        "meta": {
            "source_url": source_url,
            "year": args.year,
            "id": args.id,
            "scraped_at": scraped_at,
        }
    }

    try:
        payload["data"] = parse_xml_to_json(raw_text)
        payload["format"] = "xml"
    except ET.ParseError:
        # Si la fuente devuelve HTML, errores o texto no parseable, se guarda
        # igualmente para diagnosticar el endpoint sin perder la respuesta.
        payload["data"] = {"raw_text": raw_text}
        payload["format"] = "raw_text_fallback"

    if args.output:
        output_path = Path(args.output)
    else:
        # Nombre simple deliberado: esta salida es de inspeccion, no de lote.
        output_path = Path("data") / "raw" / f"calendario_{args.year}_{args.id}.json"

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"JSON guardado en: {output_path.resolve()}")
    print(f"Formato detectado: {payload['format']}")


if __name__ == "__main__":
    main()

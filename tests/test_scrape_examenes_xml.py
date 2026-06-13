from __future__ import annotations

# Pruebas del parser XML de examenes tabulares.

import unittest

from scrapper.tabular.scrape_examenes_xml import (
    normalize_convocatoria,
    normalize_convocatoria_key,
    parse_examenes_xml,
)


class ScrapeExamenesXmlTests(unittest.TestCase):
    def test_normalize_convocatoria_key_canonicalizes_spacing_and_case(self) -> None:
        self.assertEqual(
            normalize_convocatoria_key("  Primer   Cuatrimestre/Primera   Convocatoria- Incidencias "),
            "primer cuatrimestre / primera convocatoria - incidencias",
        )

    def test_normalize_convocatoria_maps_numeric_incidencias_code(self) -> None:
        self.assertEqual(
            normalize_convocatoria("11"),
            "Incidencias",
        )

    def test_normalize_convocatoria_maps_long_incidencias_label(self) -> None:
        self.assertEqual(
            normalize_convocatoria("Primer Cuatrimestre / Primera Convocatoria - Incidencias"),
            "Incidencias",
        )

    def test_normalize_convocatoria_trims_extraordinary_variants(self) -> None:
        self.assertEqual(
            normalize_convocatoria("  Diciembre/ convocatoria extraordinaria  "),
            "Diciembre/ convocatoria extraordinaria",
        )

    def test_parse_examenes_xml_normalizes_numeric_convocatoria_aliases(self) -> None:
        xml = """<?xml version="1.0"?>
<Examenes>
  <Titulacion id="G32" nombre="Grado" centro="ETSI" Itinerarios="0">
    <Comunes Asignaturas="1">
      <Asignatura nombre="Fitotecnia" Dia="19" Mes="2" cod_asig="606110201" Convocatoria="11" Tipo="Final" Hora="16:00" Aula="G2.8" Curso="2" Caracter="Obligatorio" Creditos="6" duracion="Cuatrimestral"/>
    </Comunes>
  </Titulacion>
</Examenes>
"""
        parsed = parse_examenes_xml(xml)

        self.assertEqual(len(parsed["examenes"]), 1)
        self.assertEqual(
            parsed["examenes"][0]["convocatoria"],
            "Incidencias",
        )


if __name__ == "__main__":
    unittest.main()

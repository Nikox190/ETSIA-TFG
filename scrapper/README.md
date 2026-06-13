# Scrapers

Esta carpeta separa las fuentes del proyecto por tipo de dato:

- `semantic/`: guias docentes y documentos de texto pensados para indexacion semantica.
- `tabular/`: calendario, horarios y examenes en formatos estructurados/tabulares.

Entradas habituales:

```powershell
python main.py
python -m scrapper.semantic.main
python -m scrapper.semantic.pipeline --courses 2023-2024:2025-2026
python -m scrapper.tabular.scrape_all_titulaciones --help
```

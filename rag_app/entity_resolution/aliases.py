from __future__ import annotations

import re

from rag_app.text_utils import normalize_text


ROMAN_VALUES = {"i": "1", "ii": "2", "iii": "3", "iv": "4", "v": "5"}
NUMBER_TO_ROMAN = {value: key for key, value in ROMAN_VALUES.items()}

TITLE_PREFIXES = (
    "grado en ",
    "grado de ",
    "doble grado en ",
    "master universitario en ",
    "master en ",
    "master oficial en ",
    "master universitario ",
    "master oficial ",
)

GENERIC_SUBJECT_TOKENS = {
    "asignatura",
    "asignaturas",
    "clase",
    "clases",
    "curso",
    "grado",
    "grados",
    "guia",
    "docente",
    "examen",
    "examenes",
    "horario",
    "aula",
    "evaluacion",
    "competencias",
    "bibliografia",
    "metodologia",
    "contenido",
    "contenidos",
    "temario",
    "ingenieria",
    "recursos",
    "energeticos",
    "explotacion",
    "medio",
    "natural",
    "mecanica",
    "informatica",
    "forestal",
    "minas",
    "minera",
}

STOP_TOKENS = {
    "a",
    "al",
    "con",
    "como",
    "cual",
    "cuando",
    "cuanto",
    "cuantos",
    "de",
    "del",
    "dime",
    "donde",
    "el",
    "en",
    "entre",
    "e",
    "la",
    "las",
    "lo",
    "los",
    "para",
    "por",
    "que",
    "se",
    "su",
    "sus",
    "tiene",
    "tienen",
    "y",
}


def normalize_alias(value: str) -> str:
    text = normalize_text(value)
    replacements = {
        r"\bbdd\b": "bases de datos",
        r"\bia\b": "inteligencia artificial",
        r"\bmates\b": "matematicas",
        r"\bmate\b": "matematicas",
        r"\bfunda\b": "fundamentos",
        r"\bprl\b": "prevencion de riesgos laborales",
        r"\bing\.?\b": "ingenieria",
    }
    for pattern, replacement in replacements.items():
        text = re.sub(pattern, replacement, text)
    text = re.sub(r"[¿?¡!,;:()\[\]{}\"'“”]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def token_list(value: str) -> list[str]:
    return [token for token in re.findall(r"[a-z0-9]+", normalize_alias(value)) if token not in STOP_TOKENS]


def distinctive_tokens(value: str) -> list[str]:
    return [token for token in token_list(value) if token not in GENERIC_SUBJECT_TOKENS]


def suffix_number(tokens: list[str]) -> str | None:
    if not tokens:
        return None
    last = tokens[-1]
    if last in ROMAN_VALUES:
        return ROMAN_VALUES[last]
    if last in NUMBER_TO_ROMAN:
        return last
    return None


def contains_phrase(haystack: str, phrase: str) -> tuple[int, int] | None:
    if not phrase:
        return None
    pattern = rf"(?<![a-z0-9]){re.escape(phrase)}(?![a-z0-9])"
    match = re.search(pattern, haystack)
    if not match:
        return None
    return match.start(), match.end()


def build_degree_aliases(canonical_name: str) -> set[str]:
    normalized = normalize_alias(canonical_name)
    aliases = _degree_name_variants(normalized)
    for value in list(aliases):
        for prefix in TITLE_PREFIXES:
            if value.startswith(prefix):
                stripped = value[len(prefix):].strip()
                if stripped:
                    aliases.add(stripped)
                    aliases.add(stripped.replace(" y ", " e "))
                    aliases.add(stripped.replace(" e ", " y "))
        if "ingenieria informatica" in value:
            aliases.update({"informatica", "grado en informatica", "grado informatica", "informatica 2010"})
        if "ingenieria mecanica" in value and not value.startswith("doble grado"):
            aliases.update({"mecanica", "grado en mecanica", "ingenieria mecanica"})
        if "ingenieria forestal y del medio natural" in value:
            aliases.update({"forestal", "ingenieria forestal", "forestal y del medio natural"})
        if "explotacion de minas y recursos energeticos" in value:
            aliases.update(
                {
                    "explotacion de minas",
                    "minas y recursos energeticos",
                    "ingenieria en explotacion de minas y recursos energeticos",
                    "grado de ingenieria en explotacion de minas y recursos energeticos",
                }
            )
    return {alias for alias in aliases if alias}


def _degree_name_variants(normalized_name: str) -> set[str]:
    variants = {normalized_name}
    without_year = re.sub(r"\b(?:plan\s*)?20\d{2}\b", " ", normalized_name)
    variants.add(without_year)
    variants.add(re.sub(r"\bplan\b", " ", without_year))
    return {re.sub(r"\s+", " ", item).strip() for item in variants if item.strip()}


def build_subject_aliases(name: str) -> set[str]:
    base = normalize_alias(name)
    aliases = {base}
    tokens = token_list(base)
    if tokens:
        if tokens[-1] in ROMAN_VALUES:
            aliases.add(" ".join([*tokens[:-1], ROMAN_VALUES[tokens[-1]]]))
        if tokens[-1] in NUMBER_TO_ROMAN:
            aliases.add(" ".join([*tokens[:-1], NUMBER_TO_ROMAN[tokens[-1]]]))
    if base == "bases de datos":
        aliases.add("bdd")
    if base == "inteligencia artificial":
        aliases.add("ia")
    if base.startswith("matematicas "):
        aliases.add(base.replace("matematicas", "mates", 1))
        aliases.add(base.replace("matematicas", "matematica", 1))
    if base == "fundamentos de programacion":
        aliases.update({"funda programacion", "fundamentos programacion"})
    if base == "fundamentos de informatica":
        aliases.update({"funda informatica", "fundamentos informatica"})
    if base == "prevencion de riesgos laborales":
        aliases.update({"prl", "riesgos laborales", "prevencion riesgos laborales"})
    if base == "fundamentos geologicos de la ingenieria":
        aliases.update({"fundamentos geologicos", "fundamentos de geologia", "geologia"})
    return {normalize_alias(alias) for alias in aliases if alias}

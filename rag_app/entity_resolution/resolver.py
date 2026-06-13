from __future__ import annotations

import re
from pathlib import Path

from rag_app.academic_course_comparison import looks_academic_course_comparison, strip_academic_course_comparison_noise
from rag_app.config import DEFAULT_SEMANTIC_MANIFEST_PATH
from rag_app.entity_resolution.aliases import (
    contains_phrase,
    distinctive_tokens,
    normalize_alias,
    suffix_number,
    token_list,
)
from rag_app.entity_resolution.catalog import CatalogIndex
from rag_app.entity_resolution.models import (
    CatalogSubject,
    EntityCandidate,
    EntityMention,
    EntityStatus,
    ResolvedEntitySet,
    ResolvedSubject,
)


class EntityResolver:
    def __init__(self, catalog: CatalogIndex) -> None:
        self.catalog = catalog

    def resolve(self, question: str) -> ResolvedEntitySet:
        normalized = normalize_alias(question)
        is_historical = looks_academic_course_comparison(question)
        resolution_question = normalize_alias(strip_academic_course_comparison_noise(question) if is_historical else question)
        degree, degree_mention = self._detect_degree(normalized)
        _resolution_degree, resolution_degree_mention = self._detect_degree(resolution_question)
        protected = _remove_spans(resolution_question, [resolution_degree_mention] if resolution_degree_mention else [])
        mode = self._detect_mode(protected)
        if is_historical and mode == "none" and _valid_subject_phrase(_trim_tail(protected)):
            mode = "specific_subject"
        topic_mentions = self._extract_topics(protected)
        subject_mentions = self._extract_subject_mentions(protected, mode=mode, topic_mentions=topic_mentions)

        trace: list[dict[str, object]] = [
            {"phase": "normalized", "question": normalized},
            {"phase": "resolution_question", "question": resolution_question},
            {"phase": "degree", "degree": degree, "mention": degree_mention.to_dict() if degree_mention else None},
            {"phase": "mode", "mode": mode},
            {"phase": "mentions", "subjects": [item.to_dict() for item in subject_mentions], "topics": [item.to_dict() for item in topic_mentions]},
        ]

        resolved: list[ResolvedSubject] = []
        ambiguities: list[ResolvedSubject] = []
        unresolved: list[EntityMention] = []
        for mention in subject_mentions:
            subject = self._resolve_subject_mention(mention, degree=degree)
            resolved.append(subject)
            trace.append({"phase": "subject_resolution", "result": subject.to_dict()})
            if subject.status == "ambiguous":
                ambiguities.append(subject)
            elif subject.status == "unresolved":
                unresolved.append(mention)

        entity_status = self._entity_status(mode, resolved, topic_mentions)
        return ResolvedEntitySet(
            mode=mode,
            entity_status=entity_status,
            degree=degree,
            subjects=tuple(resolved),
            topics=tuple(topic_mentions),
            ambiguities=tuple(ambiguities),
            unresolved_mentions=tuple(unresolved),
            trace=trace,
        )

    def _detect_degree(self, normalized_question: str) -> tuple[str | None, EntityMention | None]:
        best: tuple[int, int, int, str, str] | None = None
        for alias, canonical in self.catalog.degree_aliases():
            span = contains_phrase(normalized_question, alias)
            if not span:
                continue
            canonical_norm = normalize_alias(canonical)
            is_double = canonical_norm.startswith("doble grado")
            is_master = canonical_norm.startswith("master")
            is_grade = canonical_norm.startswith("grado")
            requested_double = "doble grado" in normalized_question
            requested_master = bool(re.search(r"\bmaster\b", normalized_question))
            requested_grade = bool(re.search(r"\bgrado\b", normalized_question))
            type_score = 0
            if requested_double:
                type_score = 4 if is_double else -2
            elif requested_master:
                type_score = 4 if is_master else -2
            elif requested_grade:
                type_score = 4 if is_grade else -2
            elif is_double:
                type_score = -1
            exact_canonical_score = 1 if alias == canonical_norm else 0
            rank = (len(alias), type_score, exact_canonical_score, canonical, alias)
            if best is None or rank[:3] > best[:3]:
                best = rank
        if best is None:
            return None, None
        start = contains_phrase(normalized_question, best[4])
        if not start:
            return best[3], None
        mention = EntityMention(text=best[4], normalized=best[4], kind="degree", start=start[0], end=start[1])
        return best[3], mention

    def _detect_mode(self, protected_question: str) -> str:
        if re.search(r"\basignaturas?\s+(?:relacionad[ao]s?\s+con|que\s+usan|que\s+utilizan|con)\b", protected_question):
            return "topic_or_related_subjects"
        if re.search(r"\b(?:busca|encuentra|lista|dame)\s+las?\s+asignaturas?\b", protected_question) and re.search(r"\b(?:matlab|software|programacion|geologia|impacto|ambiental)\b", protected_question):
            return "topic_or_related_subjects"
        if re.search(r"\b(compara|comparar|comparame|diferencias?|entre)\b", protected_question):
            return "multi_subject"
        return "specific_subject" if _has_specific_subject_intent(protected_question) else "none"

    def _extract_topics(self, protected_question: str) -> list[EntityMention]:
        patterns = (
            r"\basignaturas?\s+relacionad[ao]s?\s+con\s+(?P<topic>.+)$",
            r"\basignaturas?\s+que\s+(?:usan|utilizan)\s+(?P<topic>.+?)(?:\s+y\s+dime|\s+en\s+que|\s+del\s+grado|$)",
            r"\bcontenidos?\s+de\s+(?P<topic>programacion|geologia|impacto ambiental|matlab)\b",
        )
        topics: list[EntityMention] = []
        for pattern in patterns:
            match = re.search(pattern, protected_question)
            if not match:
                continue
            raw = _trim_tail(match.group("topic"))
            raw = _strip_intent_words(raw)
            if raw:
                topics.append(EntityMention(text=raw, normalized=normalize_alias(raw), kind="topic", start=match.start("topic"), end=match.end("topic")))
        return _dedupe_mentions(topics)

    def _extract_subject_mentions(
        self,
        protected_question: str,
        *,
        mode: str,
        topic_mentions: list[EntityMention],
    ) -> list[EntityMention]:
        if mode == "topic_or_related_subjects" and topic_mentions:
            return []
        if mode == "multi_subject":
            return self._extract_multi_subject_mentions(protected_question)
        if mode != "specific_subject":
            return []
        mention = self._extract_single_subject_mention(protected_question)
        return [mention] if mention else []

    def _extract_multi_subject_mentions(self, protected_question: str) -> list[EntityMention]:
        text = _strip_leading_multi_intent(protected_question)
        text = _trim_tail(text)
        text = _strip_intent_words(text)
        parts = [part.strip() for part in re.split(r"\s+(?:y|e|con|entre)\s+", text) if part.strip()]
        mentions: list[EntityMention] = []
        for part in parts:
            part = _strip_intent_words(_trim_tail(part))
            if _valid_subject_phrase(part):
                span = contains_phrase(protected_question, part)
                mentions.append(
                    EntityMention(text=part, normalized=normalize_alias(part), kind="subject", start=span[0] if span else -1, end=span[1] if span else -1)
                )
        return _dedupe_mentions(mentions)

    def _extract_single_subject_mention(self, protected_question: str) -> EntityMention | None:
        patterns = (
            (
                r"^\s*para\s+(?P<subject>.+?)(?:\s+en\s+(?:el|la|los|las)?\s*(?:grado|doble\s+grado|master|dame|dime|quiero|necesito|busca)\b|\s+(?:dame|dime|quiero|necesito|busca)\b|$)",
                False,
            ),
            (
                r"\bsi\s+curso\s+(?P<subject>.+?)(?:\s+en\s+(?:el|la|los|las)?\s*(?:grado|doble\s+grado|master)\b|,|\s+y\s+|$)",
                True,
            ),
            (
                r"\b(?:dame|quiero)\s+una\s+respuesta\s+corta\s+sobre\s+(?P<subject>.+?)(?:\s+con\s+(?:aula|examen|horario|sistema|forma)\b|$)",
                True,
            ),
            (
                r"\bbusca\s+informacion\s+de\s+(?P<subject>.+?)(?:\s*:\s*|\s+con\s+|\s+y\s+|$)",
                True,
            ),
            (
                r"\b(?:como\s+se\s+evalua|como\s+es\s+su\s+evaluacion|sistema\s+de\s+evaluacion\s+de|criterios\s+de\s+evaluacion\s+de)\s+(?P<subject>.+)$",
                True,
            ),
            (
                r"\bevaluacion\s+unica\s+final\s+en\s+(?P<subject>.+)$",
                True,
            ),
            (r"\b(?:que\s+)?(?:horario|aula|clase)\s+(?:tiene|se\s+imparte|se\s+da|hay\s+de)\s+(?P<subject>.+)$", True),
            (r"\ben\s+que\s+aula\s+se\s+(?:imparte|da)\s+(?P<subject>.+)$", True),
            (r"\b(?:a\s+que\s+hora|que\s+dia|cuando)\s+(?:es\s+)?(?:el\s+)?examen\s+de\s+(?P<subject>.+)$", True),
            (
                r"\bnota\s+m[ií]nima\s+.+?\bexamen\s+de\s+teoria\s+de\s+(?P<subject>.+)$",
                True,
            ),
            (
                r"\bque\s+dice\s+la\s+guia\s+sobre\s+convocatoria\s+ii\s+en\s+(?P<subject>.+)$",
                True,
            ),
            (
                r"\bque\s+dice\s+la\s+guia\s+sobre\s+.+?\s+de\s+(?P<subject>.+)$",
                True,
            ),
            (
                r"\bque\s+condiciones\s+pone\s+(?P<subject>.+?)\s+.+?\bhacer\s+media\b.*$",
                True,
            ),
            (
                r"\bque\s+parte\s+de\s+.+?\s+incluye\s+(?P<subject>.+)$",
                True,
            ),
            (
                r"\bque\s+competencias(?:\s+especificas)?\s+(?:aparecen|aparecen\s+en|se\s+trabajan\s+en|tiene)\s+(?:en\s+)?(?P<subject>.+)$",
                True,
            ),
            (
                r"\bque\s+bibliografia(?:\s+basica)?\s+(?:recomienda|aparece\s+en|tiene)\s+(?:en\s+)?(?P<subject>.+)$",
                True,
            ),
            (
                r"\bque\s+metodologias?(?:\s+docentes?)?\s+(?:usa|se\s+usa\s+en)\s+(?P<subject>.+)$",
                True,
            ),
            (
                r"\bque\s+temario\s+tiene\s+(?P<subject>.+)$",
                True,
            ),
            (
                r"\b(?:examen|examenes|horario|aula|clase|guias?(?:\s+docentes?)?|evaluacion|bibliografia|competencias|metodologia|metodologias|profesor(?:es|ado)?|temario|contenido|contenidos|practicas|software|herramientas?(?:\s+software)?(?:\s+usadas?)?)\s+(?:de|del|en|para|sobre)\s+(?P<subject>.+)$",
                True,
            ),
            (
                r"\b(?:profesor(?:es|ado)?|docentes?)\s+(?:que\s+)?(?:imparte|imparten|impartieron|da(?:n)?)\s+(?P<subject>.+)$",
                True,
            ),
            (
                r"\bquien\s+(?:da|imparte)\s+(?P<subject>.+)$",
                True,
            ),
            (
                r"\bquien\s+coordina\s+(?P<subject>.+)$",
                True,
            ),
            (
                r"\bquien\s+es\s+(?:el|la)\s+coordinador(?:a)?\s+(?:de|del|en|para)\s+(?P<subject>.+)$",
                True,
            ),
            (
                r"\bcoordinador(?:a|es)?\s+(?:de|del|en|para)\s+(?P<subject>.+)$",
                True,
            ),
            (
                r"\b(?:como\s+se\s+evalua|que\s+dice\s+la\s+guia\s+de|resume\s+el\s+temario\s+de|que\s+bibliografia\s+recomienda|que\s+competencias\s+(?:trabaja|tiene)|que\s+metodologia\s+docente\s+usa|que\s+recomendaciones\s+previas\s+da|que\s+practicas\s+hay\s+(?:en|de)|dime\s+algo\s+de|informacion\s+sobre)\s+(?P<subject>.+)$",
                True,
            ),
            (r"^(?P<subject>.+?)\s+(?:examen|horario|aula|evaluacion|competencias|bibliografia)$", True),
        )
        for pattern, strip_intent_words in patterns:
            match = re.search(pattern, protected_question)
            if not match:
                continue
            if strip_intent_words:
                raw = _trim_tail(match.group("subject"))
                raw = _strip_intent_words(raw)
            else:
                raw = normalize_alias(match.group("subject"))
            if _valid_subject_phrase(raw):
                return EntityMention(text=raw, normalized=normalize_alias(raw), kind="subject", start=match.start("subject"), end=match.end("subject"))
        raw = _trim_tail(protected_question)
        if _looks_clean_subject_phrase(raw):
            span = contains_phrase(protected_question, raw)
            return EntityMention(text=raw, normalized=normalize_alias(raw), kind="subject", start=span[0] if span else -1, end=span[1] if span else -1)
        return None

    def _resolve_subject_mention(self, mention: EntityMention, *, degree: str | None) -> ResolvedSubject:
        candidates = self.catalog.filtered_subjects(degree=degree)
        scored: list[EntityCandidate] = []
        for subject in candidates:
            score, reason = _score_subject(mention.normalized, subject, self.catalog.subject_aliases(subject))
            if score >= 70:
                scored.append(
                    EntityCandidate(
                        codigo=subject.codigo,
                        nombre=subject.nombre,
                        titulacion_nombre=subject.titulacion_nombre,
                        curso_academico=subject.curso_academico,
                        source=subject.source,
                        score=score,
                        reason=reason,
                    )
                )
        scored.sort(key=lambda item: (item.score, len(item.nombre)), reverse=True)
        if not scored:
            return ResolvedSubject(mention=mention, candidate=None, status="unresolved", reason="No hay candidatos con cobertura suficiente de la mencion.")
        best_score = scored[0].score
        best = [item for item in scored if item.score == best_score]
        unique_identity = {(item.codigo, normalize_alias(item.titulacion_nombre)) for item in best}
        if len(unique_identity) == 1:
            return ResolvedSubject(mention=mention, candidate=best[0], alternatives=tuple(scored[1:6]), status="matched", reason=best[0].reason)
        unique_degrees = {normalize_alias(item.titulacion_nombre) for item in best}
        if len(unique_degrees) > 1 and not degree:
            return ResolvedSubject(mention=mention, candidate=None, alternatives=tuple(best[:8]), status="ambiguous", reason="La misma mencion encaja con varias titulaciones.")
        return ResolvedSubject(mention=mention, candidate=best[0], alternatives=tuple(best[1:6]), status="matched", reason=best[0].reason)

    def _entity_status(self, mode: str, subjects: list[ResolvedSubject], topics: list[EntityMention]) -> EntityStatus:
        if mode == "topic_or_related_subjects" and topics:
            return "topic_only"
        if not subjects:
            return "none"
        if any(item.status == "ambiguous" for item in subjects):
            return "ambiguous"
        if any(item.status == "unresolved" for item in subjects):
            return "unresolved"
        return "matched"


def resolve_entities(
    question: str,
    *,
    academic_course: str | None = None,
    manifest_path: Path | None = DEFAULT_SEMANTIC_MANIFEST_PATH,
) -> ResolvedEntitySet:
    return EntityResolver(CatalogIndex.from_sources(academic_course=academic_course, manifest_path=manifest_path)).resolve(question)


def _score_subject(mention: str, subject: CatalogSubject, aliases: set[str]) -> tuple[int, str]:
    mention_tokens = token_list(mention)
    mention_distinctive = distinctive_tokens(mention)
    mention_suffix = suffix_number(mention_tokens)
    if not mention_tokens:
        return 0, "mencion vacia"
    if not mention_distinctive and len(mention_tokens) <= 2:
        return 0, "mencion demasiado generica"
    if mention == normalize_alias(subject.nombre):
        return 105, "nombre canonico exacto"

    best = 0
    reason = ""
    for alias in aliases:
        alias_tokens = token_list(alias)
        alias_suffix = suffix_number(alias_tokens)
        if mention_suffix and alias_suffix and mention_suffix != alias_suffix:
            continue
        if mention == alias:
            return 100, "alias exacto"
        if " ".join(mention_tokens) == " ".join(alias_tokens):
            best, reason = max((best, reason), (98, "tokens exactos"))
            continue
        if contains_phrase(mention, alias) or contains_phrase(alias, mention):
            if mention_distinctive or len(mention_tokens) > 1:
                best, reason = max((best, reason), (95, "frase alias contenida"))
        alias_distinctive = distinctive_tokens(alias)
        if mention_distinctive and all(token in alias_distinctive for token in mention_distinctive):
            ordered = _tokens_in_order(mention_distinctive, alias_distinctive)
            score = 85 if ordered else 75
            best, reason = max((best, reason), (score, "tokens distintivos cubiertos"))
        else:
            overlap = len(set(mention_distinctive) & set(alias_distinctive))
            if mention_distinctive and overlap == len(mention_distinctive) and overlap >= 2:
                best, reason = max((best, reason), (70, "cobertura parcial alta"))
    return best, reason


def _tokens_in_order(needle: list[str], haystack: list[str]) -> bool:
    index = 0
    for token in haystack:
        if index < len(needle) and token == needle[index]:
            index += 1
    return index == len(needle)


def _remove_spans(text: str, mentions: list[EntityMention]) -> str:
    chars = list(text)
    for mention in mentions:
        if mention.start < 0 or mention.end <= mention.start:
            continue
        for index in range(mention.start, min(mention.end, len(chars))):
            chars[index] = " "
    return re.sub(r"\s+", " ", "".join(chars)).strip()


def _has_specific_subject_intent(value: str) -> bool:
    return bool(
        re.search(
            r"\b(examen|examenes|horario|aula|clase|guia|guias|evalua|evaluacion|bibliografia|competencias|metodologia|metodologias|profesor|profesores|profesorado|docente|docentes|imparte|imparten|impartieron|coordina|coordinador|coordinadora|coordinadores|temario|contenido|contenidos|parte|incluye|recomendacion|recomendaciones|recomienda|practicas|software|herramienta|herramientas)\b|\bsi\s+curso\b|\bquien\s+(?:da|imparte|coordina)\b|\bquien\s+es\s+(?:el|la)\s+coordinador",
            value,
        )
    )


def _trim_tail(value: str) -> str:
    value = normalize_alias(value)
    value = re.sub(r"\b(?:en|del|de la|de|sobre)\s+(?:el\s+)?(?:grado|doble grado|master)\b.*$", "", value).strip()
    value = re.sub(r"\b(?:en|del|de la|de|sobre)\s+(?:el|la|los|las)?\s*$", "", value).strip()
    value = re.sub(r"\bcon\s+(?:aula|examen|horario|sistema|forma)\b.*$", "", value).strip()
    value = re.sub(r"\b(?:practicas\s+)?evaluacion(?:\s+y\s+examenes)?\b.*$", "", value).strip()
    value = re.sub(r"\b(?:dame|resume|explica)\s+(?:examen|examenes|horario|evaluacion|bibliografia|competencias|metodologia|temario)\b.*$", "", value).strip()
    value = re.sub(r"\b(?:sobre|para)\s+(?:practicas|evaluacion|bibliografia|competencias|metodologia|temario|contenidos?|software|herramientas?)\b.*$", "", value).strip()
    value = re.sub(r"\b(?:este curso|curso actual|curso academico|base actual)\b.*$", "", value).strip()
    value = re.sub(r"\b(?:y\s+como\s+se\s+evalua|y\s+dime\s+en\s+que\s+guia\s+aparece|y\s+en\s+que\s+aulas?)\b.*$", "", value).strip()
    value = re.sub(r"\bhay\s+(?:en|del|de la|de|sobre)\s+(?:el|la|los|las)?\s*$", "", value).strip()
    value = re.sub(r"\bhay\b$", "", value).strip()
    return value.strip()


def _looks_clean_subject_phrase(value: str) -> bool:
    value = normalize_alias(value)
    if not _valid_subject_phrase(value):
        return False
    if re.search(r"\b(?:que|como|cuando|donde|cuantos?|cuales?|lista|dime|busca|resume|explica)\b", value):
        return False
    return len(token_list(value)) <= 8


def _strip_intent_words(value: str) -> str:
    value = normalize_alias(value)
    value = re.sub(r"\bnota\s+m[ií]nima\b", " ", value)
    value = re.sub(r"\bexamen(?:es)?\s+de\s+teoria\b", " ", value)
    value = re.sub(r"\buso\s+de\s+moviles\b", " ", value)
    value = re.sub(r"\bhacer\s+media\b", " ", value)
    value = re.sub(r"\b(?:dame|quiero)\s+una\s+respuesta\s+corta\b", " ", value)
    value = re.sub(r"\bresume\s+para\s+un\s+alumno\s+de\s+\w+\b", " ", value)
    value = re.sub(r"\bexamenes?\s+(?:de|del)\s+(?:primer|segundo|tercer|cuarto|quinto|primero|segundo|tercero|cuatrimestre|junio|febrero|julio|noviembre|diciembre)\b", " ", value)
    value = re.sub(
        r"\b(?:la|el|las|los|su|sus|forma|criterios|contenido|contenidos|temario|peso|herramienta|herramientas|guia|guias|usada|usadas|usa|usan|uso|movil|moviles|examen|examenes|horario|aula|teoria|nota|minima|minimo|condicion|condiciones|pone|hacer|media|partes|parte|incluye|respuesta|corta|alumno|primero|segundo|tercero|cuatrimestre|de|del|en|sobre|para|final|oficial|convocatoria|continua|unica|docente|docentes|metodologia|metodologias|coordinador|coordinadora|coordinadores|coordina)\b",
        " ",
        value,
    )
    return re.sub(r"\s+", " ", value).strip()


def _strip_leading_multi_intent(value: str) -> str:
    value = normalize_alias(value)
    value = re.sub(r"^\s*(?:compara|comparar|comparame)\s+", "", value)
    value = re.sub(r"^\s*(?:que\s+)?diferencias?\s+(?:hay\s+)?(?:entre\s+)?", "", value)
    value = re.sub(r"^\s*(?:la|las|el|los)?\s*(?:evaluacion|competencias|bibliografia|horario|metodologia|practicas|contenidos?|temario|guias?(?:\s+docentes?)?|herramientas?|software)\s+(?:de\s+)?", "", value)
    return value.strip()


def _valid_subject_phrase(value: str) -> bool:
    tokens = token_list(value)
    if not tokens:
        return False
    if len(tokens) == 1 and tokens[0] in {"matlab", "software", "programacion", "impacto", "ambiental"}:
        return False
    return bool(distinctive_tokens(value) or len(tokens) >= 2)


def _dedupe_mentions(mentions: list[EntityMention]) -> list[EntityMention]:
    result: list[EntityMention] = []
    seen: set[tuple[str, str]] = set()
    for mention in mentions:
        key = (mention.kind, mention.normalized)
        if key in seen:
            continue
        seen.add(key)
        result.append(mention)
    return result

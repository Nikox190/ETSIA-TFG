from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Literal


EntityMode = Literal["none", "specific_subject", "multi_subject", "topic_or_related_subjects"]
EntityStatus = Literal["matched", "ambiguous", "unresolved", "topic_only", "none"]


@dataclass(slots=True, frozen=True)
class CatalogSubject:
    codigo: str
    nombre: str
    titulacion_nombre: str
    curso_academico: str | None = None
    source: str = "catalog"

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(slots=True, frozen=True)
class EntityMention:
    text: str
    normalized: str
    kind: Literal["degree", "subject", "topic"]
    start: int = -1
    end: int = -1
    confidence: float = 1.0

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(slots=True, frozen=True)
class EntityCandidate:
    codigo: str
    nombre: str
    titulacion_nombre: str
    curso_academico: str | None
    source: str
    score: int
    reason: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(slots=True, frozen=True)
class ResolvedSubject:
    mention: EntityMention
    candidate: EntityCandidate | None
    alternatives: tuple[EntityCandidate, ...] = ()
    status: EntityStatus = "unresolved"
    reason: str = ""

    def to_dict(self) -> dict[str, object]:
        return {
            "mention": self.mention.to_dict(),
            "candidate": self.candidate.to_dict() if self.candidate else None,
            "alternatives": [item.to_dict() for item in self.alternatives],
            "status": self.status,
            "reason": self.reason,
        }


@dataclass(slots=True, frozen=True)
class ResolvedEntitySet:
    mode: EntityMode
    entity_status: EntityStatus
    degree: str | None = None
    subjects: tuple[ResolvedSubject, ...] = ()
    topics: tuple[EntityMention, ...] = ()
    ambiguities: tuple[ResolvedSubject, ...] = ()
    unresolved_mentions: tuple[EntityMention, ...] = ()
    trace: list[dict[str, object]] = field(default_factory=list)

    def selected_candidates(self) -> tuple[EntityCandidate, ...]:
        return tuple(item.candidate for item in self.subjects if item.candidate and item.status == "matched")

    def subject_candidates(self) -> tuple[EntityCandidate, ...]:
        rows: list[EntityCandidate] = []
        for item in self.subjects:
            if item.candidate:
                rows.append(item.candidate)
            rows.extend(item.alternatives)
        return tuple(rows)

    def to_dict(self) -> dict[str, object]:
        return {
            "mode": self.mode,
            "entity_status": self.entity_status,
            "degree": self.degree,
            "subjects": [item.to_dict() for item in self.subjects],
            "topics": [item.to_dict() for item in self.topics],
            "ambiguities": [item.to_dict() for item in self.ambiguities],
            "unresolved_mentions": [item.to_dict() for item in self.unresolved_mentions],
            "trace": list(self.trace),
        }

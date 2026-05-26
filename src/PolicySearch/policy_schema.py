"""Schemas for batch-level decision policy search.

The policy search path optimizes a lightweight scoring policy instead of
per-sample dimension rubrics. Policies stay close to normal prompt text while
keeping enough structure for small, testable edit actions.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple


class PolicyActionType(str, Enum):
    """Allowed edit actions for a scoring policy."""

    ADD_RUBRIC = "ADD_RUBRIC"
    DELETE_RUBRIC = "DELETE_RUBRIC"
    ADD_NECESSARY_CONDITION = "ADD_NECESSARY_CONDITION"
    DELETE_NECESSARY_CONDITION = "DELETE_NECESSARY_CONDITION"
    ADD_INFORMATION = "ADD_INFORMATION"
    DELETE_INFORMATION = "DELETE_INFORMATION"


@dataclass
class PolicyItem:
    """A small editable policy item with a stable id."""

    id: str
    text: str

    @classmethod
    def from_any(cls, value: Any, default_id: str) -> "PolicyItem":
        if isinstance(value, dict):
            return cls(id=str(value.get("id", default_id)), text=str(value.get("text", "")))
        return cls(id=default_id, text=str(value))


@dataclass
class DecisionPolicy:
    """Lightweight prompt policy for literature-trace scoring."""

    name: str
    source: str = "pst"
    system_prompt: str = ""
    task_definition: str = ""
    scoring_dimensions: List[PolicyItem] = field(default_factory=list)
    score_rubrics: Dict[str, List[PolicyItem]] = field(default_factory=dict)
    necessary_conditions: Dict[str, List[PolicyItem]] = field(default_factory=dict)
    decision_guidance: List[PolicyItem] = field(default_factory=list)
    examples: List[PolicyItem] = field(default_factory=list)
    human_guidance: List[PolicyItem] = field(default_factory=list)
    output_format: str = "Scores: [score1, score2, score3, ...]"
    score_pattern: str = r"Scores:\s*\[([\d,\s]+)\]"
    score_range: Tuple[int, int] = (0, 2)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def clone(self, name: Optional[str] = None) -> "DecisionPolicy":
        cloned = deepcopy(self)
        if name:
            cloned.name = name
        return cloned

    def all_item_ids(self) -> set[str]:
        ids = set()
        for items in self.score_rubrics.values():
            ids.update(item.id for item in items)
        for items in self.necessary_conditions.values():
            ids.update(item.id for item in items)
        ids.update(item.id for item in self.scoring_dimensions)
        ids.update(item.id for item in self.decision_guidance)
        ids.update(item.id for item in self.examples)
        ids.update(item.id for item in self.human_guidance)
        return ids

    def next_item_id(self, prefix: str) -> str:
        existing = self.all_item_ids()
        idx = 1
        while True:
            item_id = f"{prefix}_{idx:03d}"
            if item_id not in existing:
                return item_id
            idx += 1

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["score_range"] = list(self.score_range)
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DecisionPolicy":
        score_rubrics = {
            str(score): [
                PolicyItem.from_any(item, f"rubric_{score}_{idx + 1:03d}")
                for idx, item in enumerate(items or [])
            ]
            for score, items in (data.get("score_rubrics") or {}).items()
        }
        necessary_conditions = {
            str(score): [
                PolicyItem.from_any(item, f"condition_{score}_{idx + 1:03d}")
                for idx, item in enumerate(items or [])
            ]
            for score, items in (data.get("necessary_conditions") or {}).items()
        }
        score_range = tuple(data.get("score_range", [0, 2]))
        return cls(
            name=data.get("name", "policy"),
            source=data.get("source", "pst"),
            system_prompt=data.get("system_prompt", ""),
            task_definition=data.get("task_definition", ""),
            scoring_dimensions=[
                PolicyItem.from_any(item, f"dimension_{idx + 1:03d}")
                for idx, item in enumerate(data.get("scoring_dimensions") or [])
            ],
            score_rubrics=score_rubrics,
            necessary_conditions=necessary_conditions,
            decision_guidance=[
                PolicyItem.from_any(item, f"guidance_{idx + 1:03d}")
                for idx, item in enumerate(data.get("decision_guidance") or [])
            ],
            examples=[
                PolicyItem.from_any(item, f"example_{idx + 1:03d}")
                for idx, item in enumerate(data.get("examples") or [])
            ],
            human_guidance=[
                PolicyItem.from_any(item, f"human_{idx + 1:03d}")
                for idx, item in enumerate(data.get("human_guidance") or [])
            ],
            output_format=data.get("output_format", "Scores: [score1, score2, score3, ...]"),
            score_pattern=data.get("score_pattern", r"Scores:\s*\[([\d,\s]+)\]"),
            score_range=(int(score_range[0]), int(score_range[1])),
            metadata=data.get("metadata") or {},
        )


@dataclass
class PolicyAction:
    """A small independently testable edit to a policy."""

    type: PolicyActionType
    target_score: Optional[int] = None
    target_section: Optional[str] = None
    content: Optional[str] = None
    content_id: Optional[str] = None
    rationale: str = ""
    expected_effect: str = ""

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PolicyAction":
        return cls(
            type=PolicyActionType(data["type"]),
            target_score=data.get("target_score"),
            target_section=data.get("target_section"),
            content=data.get("content"),
            content_id=data.get("content_id"),
            rationale=data.get("rationale", ""),
            expected_effect=data.get("expected_effect", ""),
        )

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["type"] = self.type.value
        return data

    def value_key(self) -> str:
        score = self.target_score if self.target_score is not None else "-"
        section = self.target_section or "-"
        return f"{self.type.value}|score={score}|section={section}"


@dataclass
class PolicyActionBundle:
    """A bounded set of actions applied together as one policy edit."""

    mutation_goal: str
    actions: List[PolicyAction]
    rationale: str = ""
    expected_effect: str = ""
    case_basis: List[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PolicyActionBundle":
        return cls(
            mutation_goal=data.get("edit_goal") or data.get("mutation_goal", ""),
            actions=[
                PolicyAction.from_dict(item)
                for item in data.get("actions", [])
            ],
            rationale=data.get("rationale", ""),
            expected_effect=data.get("expected_effect", ""),
            case_basis=[str(item) for item in data.get("case_basis", [])],
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "edit_goal": self.mutation_goal,
            "mutation_goal": self.mutation_goal,
            "case_basis": self.case_basis,
            "actions": [action.to_dict() for action in self.actions],
            "rationale": self.rationale,
            "expected_effect": self.expected_effect,
        }


@dataclass
class PolicyActionResult:
    """Result from applying a policy action."""

    applied: bool
    reason: str = ""
    policy: Optional[DecisionPolicy] = None

"""LLM edit proposer for decision policy search."""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Optional

import yaml

from src.llm_client import LLMClient

from .policy_renderer import format_policy_for_editing
from .policy_schema import DecisionPolicy, PolicyAction, PolicyActionBundle, PolicyActionType

logger = logging.getLogger(__name__)


class ActionProposer:
    """Proposes compact policy edits from concrete feedback cases."""

    def __init__(
        self,
        llm_client: LLMClient,
        max_tokens: int = 2048,
        temperature: float = 0.4,
        use_feedback: bool = True,
    ):
        self.llm_client = llm_client
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.use_feedback = use_feedback

    async def propose(
        self,
        policy: DecisionPolicy,
        feedback: Dict,
        num_actions: int = 4,
    ) -> List[PolicyAction]:
        bundles = await self.propose_bundles(
            policy=policy,
            feedback=feedback,
            num_bundles=1,
            max_actions_per_bundle=num_actions,
        )
        return bundles[0].actions if bundles else []

    async def propose_bundles(
        self,
        policy: DecisionPolicy,
        feedback: Dict,
        num_bundles: int = 4,
        max_actions_per_bundle: int = 3,
        return_raw: bool = False,
    ) -> List[PolicyActionBundle] | tuple[List[PolicyActionBundle], str]:
        prompt = self._build_bundle_prompt(policy, feedback, num_bundles, max_actions_per_bundle)
        response = await self.llm_client.async_call(
            system_prompt="You edit scoring policies for academic paper relationship inference.",
            user_prompt=prompt,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        bundles = self._parse_bundles(
            response,
            max_actions_per_bundle=max_actions_per_bundle,
            source=policy.source,
        )
        if return_raw:
            return bundles, response
        return bundles

    def _build_bundle_prompt(
        self,
        policy: DecisionPolicy,
        feedback: Dict,
        num_bundles: int,
        max_actions_per_bundle: int,
    ) -> str:
        task = self._task_description(policy)

        if self.use_feedback:
            payload = self._compact_feedback(feedback)
            feedback_block = f"""Feedback cases:
{json.dumps(payload, ensure_ascii=False, indent=2)}

Selection summary, if present:
{json.dumps(feedback.get("selection_summary", {}), ensure_ascii=False, indent=2)}"""
        else:
            feedback_block = "No feedback cases provided. Propose general improvements to the policy based on the task description and current policy structure."

        return f"""Improve this academic paper scoring policy.

Goal: {task["goal"]}

Score meanings:
{task["score_meanings"]}

Current policy. Existing item ids in [brackets] can be deleted:
{format_policy_for_editing(policy)}

{feedback_block}

Return valid YAML only. No markdown fence. No prose before or after YAML.
The top-level key must be exactly: edits
Write exactly {num_bundles} edits. Each edit is one child policy.
        Each edit must have 1-{max_actions_per_bundle} changes.
        Prefer add: rubric when you want to add or revise a scoring dimension.
        Prefer add: guidance when you only want a small calibration rule.
        Keep every text field under 35 words.

Allowed changes:
- add: rubric | condition | guidance | human | example
- delete: item | rubric | condition | guidance | human | example

Fields:
        - score: 0, 1, or 2, only for condition edits or PST rubric edits
        - text: new text for add
        - id: existing item id for delete

Do not include nested objects inside text.
Do not use bullets inside text.
Do not include keys other than goal, basis, changes, add, delete, score, text, id.

YAML shape:
{task["yaml_example"]}
"""

    def _compact_feedback(self, feedback: Dict) -> Dict[str, Any]:
        cases = feedback.get("cases", {})
        compact_cases = {}
        for section in ("error_cases", "success_cases"):
            compact_cases[section] = [
                {
                    "case_type": case.get("case_type"),
                    "sample_id": case.get("sample_id"),
                    "ref_id": case.get("ref_id"),
                    "gold_label": case.get("gold_label"),
                    "predicted_score": case.get("predicted_score"),
                    "note": case.get("note"),
                }
                for case in cases.get(section, [])
            ]
        return {
            "metrics": feedback.get("metrics", {}),
            "case_counts": feedback.get("case_counts", {}),
            "cases": compact_cases,
        }

    def _task_description(self, policy: DecisionPolicy) -> Dict[str, str]:
        score_lines = []
        for score in sorted(policy.score_rubrics.keys(), key=lambda x: int(x), reverse=True):
            items = policy.score_rubrics.get(score, [])
            if items:
                joined = " ".join(item.text for item in items)
                score_lines.append(f"- Score {score}: {joined[:220]}")
        return {
            "goal": policy.task_definition.strip(),
            "score_meanings": "\n".join(score_lines) or "Use the current policy's score rubrics.",
            "yaml_example": """edits:
  - goal: improve one recurring error pattern
    basis: [case_id/ref_id, case_id/ref_id]
    changes:
      - add: condition
        score: 2
        text: Add a concise necessary condition for assigning the high score.
      - add: guidance
        text: Add a short calibration rule that preserves correct decisions.""",
        }

    def _parse_bundles(
        self,
        response: str,
        max_actions_per_bundle: int,
        source: str = "pst",
    ) -> List[PolicyActionBundle]:
        data = self._extract_yaml(response)
        if not data:
            logger.warning("Failed to parse edit proposer response")
            return []

        raw_edits = data.get("edits")
        if raw_edits is None:
            raw_edits = data.get(
                "edit",
                data.get(
                    "edit_bundles",
                    data.get(
                        "bundles",
                        data.get("recommendations", data.get("mutations", [])),
                    ),
                ),
            )
        if isinstance(raw_edits, dict):
            raw_edits = [raw_edits]

        bundles = []
        for item in raw_edits or []:
            if not isinstance(item, dict):
                continue
            try:
                bundle = self._edit_to_bundle(
                    item,
                    max_actions_per_bundle=max_actions_per_bundle,
                    source=source,
                )
            except Exception as exc:
                logger.warning("Skipping invalid edit %s: %s", item, exc)
                continue
            if bundle.actions:
                bundles.append(bundle)
        return bundles

    def _edit_to_bundle(
        self,
        item: Dict[str, Any],
        max_actions_per_bundle: int,
        source: str = "pst",
    ) -> PolicyActionBundle:
        actions = []
        raw_changes = item.get("changes")
        if raw_changes is None:
            raw_changes = item.get("actions", item.get("change", []))
        if isinstance(raw_changes, dict):
            raw_changes = [raw_changes]

        for change in raw_changes or []:
            action = self._change_to_action(change, source=source)
            if action is not None:
                actions.append(action)
            if len(actions) >= max_actions_per_bundle:
                break

        return PolicyActionBundle(
            mutation_goal=str(item.get("goal") or item.get("edit_goal") or item.get("mutation_goal") or ""),
            case_basis=[str(x) for x in item.get("basis", item.get("case_basis", [])) or []],
            rationale=str(item.get("why") or item.get("rationale") or ""),
            expected_effect=str(item.get("effect") or item.get("expected_effect") or ""),
            actions=actions,
        )

    def _change_to_action(self, change: Dict[str, Any], source: str = "pst") -> Optional[PolicyAction]:
        if not isinstance(change, dict):
            return None

        if "type" in change:
            return self._legacy_action(change)

        add_target = self._clean_target(change.get("add"))
        delete_target = self._clean_target(change.get("delete") or change.get("remove"))
        if add_target:
            return self._add_action(add_target, change, source=source)
        if delete_target:
            return self._delete_action(delete_target, change, source=source)
        return None

    def _add_action(self, target: str, change: Dict[str, Any], source: str = "pst") -> Optional[PolicyAction]:
        text = str(change.get("text") or change.get("content") or "").strip()
        if not text:
            return None

        if target == "rubric" and source == "relish":
            return PolicyAction(
                type=PolicyActionType.ADD_RUBRIC,
                target_section="scoring_dimensions",
                content=text,
                rationale=str(change.get("why", "")),
            )
        if target == "rubric":
            score = self._score(change, text=text)
            if score is None:
                return self._fallback_guidance_action(text, change)
            return PolicyAction(
                type=PolicyActionType.ADD_RUBRIC,
                target_score=score,
                content=text,
                rationale=str(change.get("why", "")),
            )
        if target in {"condition", "necessary_condition"}:
            score = self._score(change, text=text)
            if score is None:
                return self._fallback_guidance_action(text, change)
            return PolicyAction(
                type=PolicyActionType.ADD_NECESSARY_CONDITION,
                target_score=score,
                content=text,
                rationale=str(change.get("why", "")),
            )

        section = self._info_section(target)
        if section:
            return PolicyAction(
                type=PolicyActionType.ADD_INFORMATION,
                target_section=section,
                content=text,
                rationale=str(change.get("why", "")),
            )
        return None

    def _delete_action(self, target: str, change: Dict[str, Any], source: str = "pst") -> Optional[PolicyAction]:
        content_id = change.get("id") or change.get("content_id")
        text = change.get("text") or change.get("content")

        if target == "rubric" and source == "relish":
            return PolicyAction(
                type=PolicyActionType.DELETE_RUBRIC,
                target_section="scoring_dimensions",
                content_id=content_id,
                content=text,
            )
        if target == "item" and content_id:
            return self._delete_by_id(str(content_id), text)
        if target == "rubric":
            return PolicyAction(
                type=PolicyActionType.DELETE_RUBRIC,
                target_score=self._score(change, content_id=content_id, text=text),
                content_id=content_id,
                content=text,
            )
        if target in {"condition", "necessary_condition"}:
            return PolicyAction(
                type=PolicyActionType.DELETE_NECESSARY_CONDITION,
                target_score=self._score(change, content_id=content_id, text=text),
                content_id=content_id,
                content=text,
            )

        section = self._info_section(target)
        if section:
            return PolicyAction(
                type=PolicyActionType.DELETE_INFORMATION,
                target_section=section,
                content_id=content_id,
                content=text,
            )
        return None

    def _delete_by_id(self, content_id: str, text: Any = None) -> Optional[PolicyAction]:
        if content_id.startswith("rubric_"):
            return PolicyAction(
                type=PolicyActionType.DELETE_RUBRIC,
                target_score=self._score({}, content_id=content_id),
                content_id=content_id,
                content=text,
            )
        if content_id.startswith("condition_"):
            return PolicyAction(
                type=PolicyActionType.DELETE_NECESSARY_CONDITION,
                target_score=self._score({}, content_id=content_id),
                content_id=content_id,
                content=text,
            )
        if content_id.startswith("human_"):
            section = "human_guidance"
        elif content_id.startswith("example_"):
            section = "examples"
        else:
            section = "decision_guidance"

        return PolicyAction(
            type=PolicyActionType.DELETE_INFORMATION,
            target_section=section,
            content_id=content_id,
            content=text,
        )

    def _legacy_action(self, change: Dict[str, Any]) -> Optional[PolicyAction]:
        action_type = str(change.get("type", ""))
        aliases = {
            "ADD_RUBRIC": (PolicyActionType.ADD_RUBRIC, None),
            "DELETE_RUBRIC": (PolicyActionType.DELETE_RUBRIC, None),
            "ADD_NECESSARY_CONDITION": (PolicyActionType.ADD_NECESSARY_CONDITION, None),
            "DELETE_NECESSARY_CONDITION": (PolicyActionType.DELETE_NECESSARY_CONDITION, None),
            "ADD_INFORMATION": (PolicyActionType.ADD_INFORMATION, None),
            "DELETE_INFORMATION": (PolicyActionType.DELETE_INFORMATION, None),
            "ADD_HUMAN_GUIDANCE": (PolicyActionType.ADD_INFORMATION, "human_guidance"),
            "DELETE_HUMAN_GUIDANCE": (PolicyActionType.DELETE_INFORMATION, "human_guidance"),
            "ADD_DECISION_GUIDANCE": (PolicyActionType.ADD_INFORMATION, "decision_guidance"),
            "DELETE_DECISION_GUIDANCE": (PolicyActionType.DELETE_INFORMATION, "decision_guidance"),
            "ADD_EXAMPLE": (PolicyActionType.ADD_INFORMATION, "examples"),
            "DELETE_EXAMPLE": (PolicyActionType.DELETE_INFORMATION, "examples"),
        }
        if action_type not in aliases:
            return None
        normalized_type, section = aliases[action_type]
        return PolicyAction(
            type=normalized_type,
            target_score=change.get("target_score"),
            target_section=change.get("target_section") or section,
            content=change.get("content") or change.get("text"),
            content_id=change.get("content_id") or change.get("id"),
            rationale=str(change.get("rationale", "")),
            expected_effect=str(change.get("expected_effect", "")),
        )

    def _fallback_guidance_action(self, text: str, change: Dict[str, Any]) -> PolicyAction:
        return PolicyAction(
            type=PolicyActionType.ADD_INFORMATION,
            target_section="decision_guidance",
            content=text,
            rationale=str(change.get("why", "")),
        )

    def _score(self, change: Dict[str, Any], content_id: Any = None, text: Any = None) -> Optional[int]:
        value = change.get("score") or change.get("target_score")
        if value is None and content_id:
            match = re.search(r"_(\d)_", str(content_id))
            if match:
                value = match.group(1)
        if value is None and text:
            value = self._infer_score_from_text(str(text))
        if value is None:
            return None
        try:
            score = int(value)
        except (TypeError, ValueError):
            return None
        if score not in {0, 1, 2}:
            return None
        return score

    def _infer_score_from_text(self, text: str) -> Optional[int]:
        patterns = [
            r"\bscore\s*[:=]?\s*([012])\b",
            r"\bscore\s+(?:of\s+)?([012])\b",
            r"\b([012])\s*-\s*score\b",
        ]
        for pattern in patterns:
            match = re.search(pattern, text, flags=re.IGNORECASE)
            if match:
                return int(match.group(1))
        return None

    def _info_section(self, target: str) -> Optional[str]:
        if target in {"guidance", "decision_guidance", "info", "information"}:
            return "decision_guidance"
        if target in {"human", "human_guidance"}:
            return "human_guidance"
        if target in {"dimension", "dimensions", "scoring_dimension", "scoring_dimensions"}:
            return "scoring_dimensions"
        if target in {"example", "examples"}:
            return "examples"
        return None

    def _clean_target(self, value: Any) -> str:
        return str(value or "").strip().lower().replace("-", "_").replace(" ", "_")

    def _extract_yaml(self, text: str) -> Dict[str, Any]:
        fence = re.search(r"```(?:yaml|yml)?\s*(.*?)\s*```", text, flags=re.DOTALL)
        if fence:
            text = fence.group(1)

        parsed = self._safe_yaml_load(text)
        if isinstance(parsed, dict):
            return parsed

        start = text.find("edits:")
        if start >= 0:
            parsed = self._safe_yaml_load(text[start:])
            if isinstance(parsed, dict):
                return parsed

        return self._extract_json(text)

    def _safe_yaml_load(self, text: str) -> Any:
        text = self._normalize_yaml_text(text)
        try:
            return yaml.safe_load(text)
        except yaml.YAMLError:
            return None

    def _normalize_yaml_text(self, text: str) -> str:
        normalized = []
        scalar_keys = {
            "goal",
            "text",
            "why",
            "rationale",
            "effect",
            "expected_effect",
            "content",
            "mutation_goal",
            "edit_goal",
        }
        for line in text.splitlines():
            match = re.match(r"^(\s*)([A-Za-z_][A-Za-z0-9_]*):\s*(.+)$", line)
            if match:
                indent, key, value = match.groups()
                stripped = value.strip()
                if key in scalar_keys and stripped and not stripped.startswith(("|", ">", "[", "{", '"', "'")):
                    escaped = stripped.replace("\\", "\\\\").replace('"', '\\"')
                    line = f'{indent}{key}: "{escaped}"'
            normalized.append(line)
        return "\n".join(normalized)

    def _extract_json(self, text: str) -> Dict[str, Any]:
        fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
        if fence:
            text = fence.group(1)
        else:
            start = text.find("{")
            end = text.rfind("}")
            if start < 0 or end <= start:
                return {}
            text = text[start:end + 1]

        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return {}

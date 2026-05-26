"""Apply small policy edit actions."""

from __future__ import annotations

from typing import List, Optional

from .policy_schema import (
    DecisionPolicy,
    PolicyAction,
    PolicyActionResult,
    PolicyActionType,
    PolicyItem,
)


INFO_SECTIONS = {"decision_guidance", "examples", "human_guidance", "scoring_dimensions"}


class PolicyEditor:
    """Applies one or more small actions to decision policies."""

    def apply(self, policy: DecisionPolicy, action: PolicyAction, name: Optional[str] = None) -> PolicyActionResult:
        new_policy = policy.clone(name=name)

        if action.type == PolicyActionType.ADD_RUBRIC:
            return self._add_rubric_item(new_policy, action)
        if action.type == PolicyActionType.DELETE_RUBRIC:
            if action.target_section == "scoring_dimensions":
                return self._delete_dimension_item(new_policy, action)
            return self._delete_score_item(new_policy, action, "score_rubrics")
        if action.type == PolicyActionType.ADD_NECESSARY_CONDITION:
            return self._add_score_item(new_policy, action, "necessary_conditions", "condition")
        if action.type == PolicyActionType.DELETE_NECESSARY_CONDITION:
            return self._delete_score_item(new_policy, action, "necessary_conditions")
        if action.type == PolicyActionType.ADD_INFORMATION:
            return self._add_info_item(new_policy, action)
        if action.type == PolicyActionType.DELETE_INFORMATION:
            return self._delete_info_item(new_policy, action)

        return PolicyActionResult(applied=False, reason=f"Unsupported action type: {action.type}")

    def apply_many(self, policy: DecisionPolicy, actions: List[PolicyAction], name: Optional[str] = None) -> PolicyActionResult:
        current = policy.clone(name=name)
        for idx, action in enumerate(actions):
            result = self.apply(current, action, name=name)
            if not result.applied or result.policy is None:
                return PolicyActionResult(
                    applied=False,
                    reason=f"Action {idx + 1} failed: {result.reason}",
                    policy=current,
                )
            current = result.policy
        return PolicyActionResult(applied=True, reason="Applied all actions", policy=current)

    def _add_score_item(
        self,
        policy: DecisionPolicy,
        action: PolicyAction,
        attr_name: str,
        id_prefix: str,
    ) -> PolicyActionResult:
        if action.target_score is None:
            return PolicyActionResult(False, "target_score is required")
        if not action.content or not action.content.strip():
            return PolicyActionResult(False, "content is required")

        score = str(action.target_score)
        collection = getattr(policy, attr_name)
        collection.setdefault(score, [])
        item_id = policy.next_item_id(f"{id_prefix}_{score}")
        collection[score].append(PolicyItem(id=item_id, text=action.content.strip()))
        return PolicyActionResult(True, f"Added {item_id}", policy)

    def _add_rubric_item(self, policy: DecisionPolicy, action: PolicyAction) -> PolicyActionResult:
        if action.target_section == "scoring_dimensions" or action.target_score is None:
            if not action.content or not action.content.strip():
                return PolicyActionResult(False, "content is required")
            item_id = policy.next_item_id("dimension")
            policy.scoring_dimensions.append(PolicyItem(id=item_id, text=action.content.strip()))
            return PolicyActionResult(True, f"Added {item_id}", policy)
        return self._add_score_item(policy, action, "score_rubrics", "rubric")

    def _delete_dimension_item(self, policy: DecisionPolicy, action: PolicyAction) -> PolicyActionResult:
        removed = self._remove_item(policy.scoring_dimensions, action.content_id, action.content)
        if not removed:
            return PolicyActionResult(False, "No matching dimension found")
        return PolicyActionResult(True, "Deleted dimension", policy)

    def _delete_score_item(self, policy: DecisionPolicy, action: PolicyAction, attr_name: str) -> PolicyActionResult:
        if action.target_score is None:
            return PolicyActionResult(False, "target_score is required")
        score = str(action.target_score)
        collection = getattr(policy, attr_name)
        items = collection.get(score, [])
        removed = self._remove_item(items, action.content_id, action.content)
        if not removed:
            return PolicyActionResult(False, "No matching item found")
        collection[score] = items
        return PolicyActionResult(True, "Deleted item", policy)

    def _add_info_item(self, policy: DecisionPolicy, action: PolicyAction) -> PolicyActionResult:
        section = action.target_section
        if section not in INFO_SECTIONS:
            return PolicyActionResult(False, f"target_section must be one of {sorted(INFO_SECTIONS)}")
        if not action.content or not action.content.strip():
            return PolicyActionResult(False, "content is required")

        items = getattr(policy, section)
        item_id = policy.next_item_id(section.rstrip("s"))
        items.append(PolicyItem(id=item_id, text=action.content.strip()))
        return PolicyActionResult(True, f"Added {item_id}", policy)

    def _delete_info_item(self, policy: DecisionPolicy, action: PolicyAction) -> PolicyActionResult:
        section = action.target_section
        if section not in INFO_SECTIONS:
            return PolicyActionResult(False, f"target_section must be one of {sorted(INFO_SECTIONS)}")

        items = getattr(policy, section)
        removed = self._remove_item(items, action.content_id, action.content)
        if not removed:
            return PolicyActionResult(False, "No matching item found")
        setattr(policy, section, items)
        return PolicyActionResult(True, "Deleted item", policy)

    def _remove_item(
        self,
        items: List[PolicyItem],
        content_id: Optional[str],
        content: Optional[str],
    ) -> bool:
        if content_id:
            before = len(items)
            items[:] = [item for item in items if item.id != content_id]
            return len(items) < before

        if content:
            needle = content.strip()
            before = len(items)
            items[:] = [item for item in items if item.text.strip() != needle]
            return len(items) < before

        return False

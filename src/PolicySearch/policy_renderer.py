"""Rendering and loading helpers for decision policies.

This anonymous release intentionally does not include task-specific seed rubrics.
Provide a seed policy YAML/JSON through ``policy.seed_policy`` in the run config.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import yaml

from .policy_schema import DecisionPolicy, PolicyItem


def _as_items(values: Any, prefix: str) -> List[PolicyItem]:
    return [
        PolicyItem.from_any(item, f"{prefix}_{idx + 1:03d}")
        for idx, item in enumerate(values or [])
    ]


def load_seed_policy(path: str, source: str | None = None, name: str | None = None) -> DecisionPolicy:
    """Load a seed policy from a YAML or JSON file.

    The file should follow ``DecisionPolicy.to_dict()``. Only a template is
    shipped with this release; experiment-specific initial policies are kept
    outside the anonymous code package.
    """
    seed_path = Path(path)
    with seed_path.open("r", encoding="utf-8") as f:
        if seed_path.suffix.lower() == ".json":
            data = json.load(f)
        else:
            data = yaml.safe_load(f)

    if not isinstance(data, dict):
        raise ValueError(f"Seed policy must be a mapping: {seed_path}")
    if source is not None:
        data["source"] = source
    if name is not None:
        data["name"] = name
    policy = DecisionPolicy.from_dict(data)
    if not policy.task_definition.strip():
        raise ValueError("Seed policy must define task_definition.")
    if not policy.score_rubrics:
        raise ValueError("Seed policy must define score_rubrics.")
    policy.metadata.setdefault("seed_policy_path", str(seed_path))
    return policy


def format_items(items: List[PolicyItem], include_ids: bool = False) -> str:
    lines = []
    for item in items:
        if include_ids:
            lines.append(f"- [{item.id}] {item.text}")
        else:
            lines.append(f"- {item.text}")
    return "\n".join(lines)


def format_policy_for_editing(policy: DecisionPolicy) -> str:
    """Format a policy with item ids so an LLM can propose precise edits."""
    sections = [
        f"name: {policy.name}",
        f"source: {policy.source}",
        "",
        "task_definition:",
        policy.task_definition.strip(),
        "",
        "scoring_dimensions:",
        format_items(policy.scoring_dimensions, include_ids=True) or "(none)",
        "",
        "score_rubrics:",
    ]
    for score in sorted(policy.score_rubrics.keys(), reverse=True):
        sections.append(f"  Score {score}:")
        sections.append(format_items(policy.score_rubrics.get(score, []), include_ids=True) or "  (none)")
    sections.append("")
    sections.append("necessary_conditions:")
    for score in sorted(policy.necessary_conditions.keys(), reverse=True):
        sections.append(f"  Score {score}:")
        sections.append(format_items(policy.necessary_conditions.get(score, []), include_ids=True) or "  (none)")
    sections.append("")
    sections.append("decision_guidance:")
    sections.append(format_items(policy.decision_guidance, include_ids=True) or "(none)")
    sections.append("")
    sections.append("human_guidance:")
    sections.append(format_items(policy.human_guidance, include_ids=True) or "(none)")
    sections.append("")
    sections.append("examples:")
    sections.append(format_items(policy.examples, include_ids=True) or "(none)")
    return "\n".join(sections)


def render_user_prompt(policy: DecisionPolicy, main_text: str, refs_text: str, num_refs: int) -> str:
    """Render the policy into a scoring prompt for one target paper."""
    lines = [
        "## Target Paper",
        main_text.strip(),
        "",
        "## Candidate Papers",
        refs_text.strip(),
        "",
        "## Task",
        policy.task_definition.strip(),
        "",
        f"## Rate Each Candidate Paper (1 to {num_refs})",
        "Use the scoring policy below.",
        "",
    ]

    if policy.scoring_dimensions:
        lines.append("### Scoring Dimensions")
        lines.append(format_items(policy.scoring_dimensions))
        lines.append("")

    lines.append("### Scoring Rubrics")
    for score in sorted(policy.score_rubrics.keys(), key=lambda x: int(x), reverse=True):
        lines.append(f"Score {score}:")
        lines.append(format_items(policy.score_rubrics.get(score, [])) or "- (none)")
        lines.append("")

    if any(policy.necessary_conditions.values()):
        lines.append("### Necessary Conditions")
        for score in sorted(policy.necessary_conditions.keys(), key=lambda x: int(x), reverse=True):
            items = policy.necessary_conditions.get(score, [])
            if items:
                lines.append(f"To assign Score {score}, the following must be satisfied:")
                lines.append(format_items(items))
                lines.append("")

    if policy.decision_guidance:
        lines.append("### Decision Guidance")
        lines.append(format_items(policy.decision_guidance))
        lines.append("")

    if policy.human_guidance:
        lines.append("### Human Guidance")
        lines.append(format_items(policy.human_guidance))
        lines.append("")

    if policy.examples:
        lines.append("### Examples")
        lines.append(format_items(policy.examples))
        lines.append("")

    lines.extend([
        "Respond in exactly this format:",
        policy.output_format,
        "",
        "Do not output any extra scores, and keep scores in candidate order.",
    ])
    return "\n".join(lines)


def render_prompt_config(policy: DecisionPolicy) -> Dict[str, Any]:
    """Render a policy to a prompt YAML-compatible dictionary."""
    min_score, max_score = policy.score_range
    return {
        "name": policy.name,
        "description": "Decision policy generated by policy search",
        "score_range": [min_score, max_score],
        "system_prompt": policy.system_prompt,
        "user_prompt": render_user_prompt(
            policy,
            main_text="{main_text}",
            refs_text="{refs_text}",
            num_refs="{num_refs}",
        ),
        "score_pattern": policy.score_pattern,
        "metadata": policy.metadata,
    }

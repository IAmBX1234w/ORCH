"""Rubric-based structure critic (critic_version="rubric"), inspired by ARCANE (arXiv 2512.06196).

Instead of one holistic approve/reject prompt with fixed criteria, the critic

  1. generates a RUBRIC once per task: 4-6 weighted, checkable criteria (weights sum to 1),
     cached so every candidate structure for the same task is judged by the same rubric;
  2. scores each candidate against every criterion (0 to 1) and takes the weighted sum;
  3. approves when the score reaches a threshold (llms.rubric_threshold, default 0.75).

Cheap deterministic checks run first and reject outright (empty managers, absurd depth).
Agent counts are still validated by the original critic code before this module is reached.

Differences from the paper (do not claim them): the rubric generator is prompted, not trained
with SFT/GSPO; criteria are scored by one LLM call, not separate verifiers; the rubric judges
team hierarchies, not document outputs. The generator loop also keeps the BEST-scoring attempt
(best-of-K) when no attempt reaches the threshold.

The LLM call is injected (``call_llm``) so the logic can be tested without a model.
"""
import hashlib
import json
from typing import Any, Callable, Dict, List, Optional, Tuple

DEFAULT_THRESHOLD = 0.75
MAX_DEPTH = 4

_RUBRIC_CACHE: Dict[str, Dict[str, Any]] = {}

RUBRIC_SYSTEM = ("You write evaluation rubrics for multi-agent team hierarchies. "
                 "Respond with valid JSON only.")

SCORE_SYSTEM = ("You score a proposed team hierarchy against a rubric, criterion by criterion. "
                "Judge each criterion independently and consistently. Respond with valid JSON only.")


def rule_violations(structure: Dict[str, Any]) -> List[str]:
    """Deterministic checks that need no LLM."""
    problems: List[str] = []

    def walk(node, depth):
        if "root_manager" in node:
            node = node["root_manager"]
        name = node.get("team_name", "?")
        children = node.get("children", [])
        if depth > MAX_DEPTH:
            problems.append(f"hierarchy deeper than {MAX_DEPTH} levels at '{name}'")
        if not children:
            problems.append(f"manager '{name}' has no children")
        for child in children:
            if child.get("type") == "worker":
                if int(child.get("count", 0)) < 1:
                    problems.append(f"worker group under '{name}' has count < 1")
            elif child.get("type") == "manager":
                walk(child, depth + 1)

    walk(structure, 1)
    return problems


def _normalise(criteria: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    cleaned = [{"criterion": str(c["criterion"]).strip(), "weight": max(float(c.get("weight", 0)), 0.0)}
               for c in criteria if str(c.get("criterion", "")).strip()]
    if not cleaned:
        raise ValueError("rubric has no criteria")
    total = sum(c["weight"] for c in cleaned)
    for c in cleaned:
        c["weight"] = round(c["weight"] / total if total > 0 else 1.0 / len(cleaned), 4)
    return cleaned


def make_rubric(mission: str, worker_summary: str, capabilities: str, manager_text: str,
                call_llm: Callable[[str, str, str], str]) -> Tuple[List[Dict[str, Any]], str]:
    """Return (criteria, prompt). Cached per task so all candidates share one rubric."""
    key = hashlib.sha256(f"{mission}|{worker_summary}".encode()).hexdigest()[:16]
    if key in _RUBRIC_CACHE:
        hit = _RUBRIC_CACHE[key]
        return hit["criteria"], hit["prompt"]
    prompt = f"""Write a rubric for judging team hierarchies for this mission.

**MISSION**: {mission}

**AVAILABLE AGENTS**: {worker_summary}

**AGENT CAPABILITIES**:
{capabilities}

**MANAGER TYPES**:
{manager_text}

Write 4 to 6 criteria. Each criterion must be:
- a single sentence that can be verified by reading the proposed hierarchy JSON together with the mission,
- about whether the hierarchy lets THIS mission be done well with THESE agents (coverage of what the mission
  needs, fit of manager types to how the work must be coordinated, no needless layers or micromanagement),
- independent of the other criteria.
Give each criterion a weight between 0 and 1; weights must sum to 1.

Return JSON: {{"criteria": [{{"criterion": "...", "weight": 0.3}}, ...]}}"""
    raw = call_llm(RUBRIC_SYSTEM, prompt, "rubric")
    criteria = _normalise(json.loads(raw)["criteria"])
    _RUBRIC_CACHE[key] = {"criteria": criteria, "prompt": prompt}
    return criteria, prompt


def score_structure(structure: Dict[str, Any], criteria: List[Dict[str, Any]], mission: str,
                    call_llm: Callable[[str, str, str], str]) -> Tuple[float, List[Dict[str, Any]], str, str]:
    numbered = "\n".join(f"{i}. (weight {c['weight']}) {c['criterion']}" for i, c in enumerate(criteria))
    prompt = f"""**MISSION**: {mission}

**PROPOSED TEAM HIERARCHY**:
```json
{json.dumps(structure, indent=2)}
```

**RUBRIC**:
{numbered}

For each criterion give a score from 0.0 (not met) to 1.0 (fully met) and a one-sentence reason.
Return JSON: {{"scores": [{{"index": 0, "score": 0.0, "reason": "..."}}, ...]}} with one entry per criterion."""
    raw = call_llm(SCORE_SYSTEM, prompt, "scores")
    entries = {int(e["index"]): e for e in json.loads(raw)["scores"]}
    rows, total = [], 0.0
    for i, c in enumerate(criteria):
        e = entries.get(i, {"score": 0.0, "reason": "not scored"})
        s = min(max(float(e["score"]), 0.0), 1.0)
        total += c["weight"] * s
        rows.append({"criterion": c["criterion"], "weight": c["weight"], "score": s, "reason": e.get("reason", "")})
    return round(total, 4), rows, prompt, raw


def rubric_critique(structure, mission, worker_summary, capabilities, manager_text,
                    call_llm, threshold: float = DEFAULT_THRESHOLD) -> Dict[str, Any]:
    """Return dict(approved, explanation, suggestions, score, rubric, scores, prompt, response)."""
    problems = rule_violations(structure)
    if problems:
        return {"approved": False, "score": 0.0, "rubric": [], "scores": [], "prompt": "(rule check)",
                "response": "; ".join(problems),
                "explanation": "Rule check failed: " + "; ".join(problems),
                "suggestions": "Fix these structural problems: " + "; ".join(problems)}
    criteria, rubric_prompt = make_rubric(mission, worker_summary, capabilities, manager_text, call_llm)
    score, rows, prompt, raw = score_structure(structure, criteria, mission, call_llm)
    weakest = sorted(rows, key=lambda r: (r["score"] * r["weight"] - r["weight"]))[:2]
    approved = score >= threshold
    explanation = f"Rubric score {score:.2f} (threshold {threshold:.2f}). " + " ".join(
        f"[{r['score']:.1f}] {r['criterion']} - {r['reason']}" for r in weakest if r["score"] < 1.0)
    suggestions = "Raise the weakest criteria: " + "; ".join(r["criterion"] for r in weakest if r["score"] < 1.0)
    return {"approved": approved, "score": score, "rubric": criteria, "scores": rows,
            "prompt": prompt, "response": raw, "explanation": explanation.strip(),
            "suggestions": suggestions if not approved else ""}

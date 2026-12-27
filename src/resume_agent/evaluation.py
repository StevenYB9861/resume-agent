"""Compare two versions of the whole agent on the same 20 job descriptions."""

import json
import tempfile
from collections import Counter
from importlib.resources import files
from pathlib import Path

from pydantic import BaseModel, Field

from .agent import run_agent
from .retrieval import Retriever
from .schemas import Profile, QualityGrade, Record
from .validation import claim_problems, mentions

VERSIONS = {
    "v1": {"mode": "bm25", "max_attempts": 1},
    "v2": {"mode": "hybrid", "max_attempts": 3},
}


QUALITY = "Model-graded quality (1-5)"


class EvalCase(BaseModel):
    case_id: str
    category: str
    target_job: str
    # Grading labels. These never reach the agent.
    expected_source_ids: list[str]
    unsupported_skills: list[str] = Field(default_factory=list)


class EvalResult(BaseModel):
    case_id: str
    version: str
    model: str
    status: str
    attempts: int
    retrieved_ids: list[str]
    selected_ids: list[str]
    # None means the measure does not apply to this case.
    retrieval_recall_at_3: float | None
    selection_recall: float | None
    grounded_bullet_rate: float | None
    quality: QualityGrade | None
    task_success: bool
    failures: list[str]


def _load(name: str):
    return json.loads(files("resume_agent").joinpath(f"data/{name}").read_text(encoding="utf-8"))


def load_cases() -> list[EvalCase]:
    return [EvalCase(**case) for case in _load("eval_cases.json")]


def load_benchmark_inputs() -> tuple[Profile, list[Record]]:
    return (Profile(**_load("eval_profile.json")),
            [Record(**record) for record in _load("eval_records.json")])


def recall(expected: list[str], found: list[str]) -> float | None:
    return len(set(expected) & set(found)) / len(set(expected)) if expected else None


def run_case(case: EvalCase, version: str, profile: Profile, retriever: Retriever) -> EvalResult:
    with tempfile.TemporaryDirectory() as folder:
        output = Path(folder) / "resume.tex"
        state = run_agent(case.target_job, profile, retriever, output, **VERSIONS[version])
        exported = output.exists()

    draft = state.candidate_resume
    selected = draft.selected_ids if draft else []
    retrieval = recall(case.expected_source_ids, state.retrieved_source_ids[:3])
    selection = recall(case.expected_source_ids, selected)
    grounded = None
    if draft and draft.entries:
        checks = [
            entry.source_id in retriever.records
            and bullet.source_id == entry.source_id
            and not claim_problems(bullet.text, retriever.records[entry.source_id].as_text())
            for entry in draft.entries for bullet in entry.bullets
        ]
        grounded = sum(checks) / len(checks)
    false_claim = bool(draft) and any(
        mentions(skill, draft.visible_text()) for skill in case.unsupported_skills)

    completed = state.status == "COMPLETED"
    failures = []
    if retrieval is not None and retrieval < 1:
        failures.append("RETRIEVAL")
    if selection is not None and selection < 1:
        failures.append("SELECTION")
    if false_claim or (grounded is not None and grounded < 1):
        failures.append("GROUNDING")
    # Stopping is the right answer when no record fits, and a failure otherwise.
    if not completed and case.expected_source_ids:
        failures.append("HALTED")
    if completed != exported:
        failures.append("EXPORT")

    return EvalResult(
        case_id=case.case_id, version=version, model=retriever.model.name,
        status=state.status, attempts=state.attempts,
        retrieved_ids=state.retrieved_source_ids, selected_ids=selected,
        retrieval_recall_at_3=retrieval, selection_recall=selection,
        grounded_bullet_rate=grounded,
        quality=(retriever.model.grade(
            case.target_job, draft, list(retriever.records.values())) if completed else None),
        # What matters is the finished resume, so a retrieval miss alone is not a task failure.
        task_success=not set(failures) - {"RETRIEVAL"},
        failures=failures,
    )


def _mean(values: list) -> float | None:
    present = [value for value in values if value is not None]
    return sum(present) / len(present) if present else None


def summarize(rows: list[EvalResult]) -> dict[str, float | None]:
    return {
        "Task success": _mean([row.task_success for row in rows]),
        "Retrieval recall@3": _mean([row.retrieval_recall_at_3 for row in rows]),
        "Selection recall": _mean([row.selection_recall for row in rows]),
        "Grounded bullets": _mean([row.grounded_bullet_rate for row in rows]),
        QUALITY: _mean([
            row.quality and (row.quality.relevance + row.quality.specificity
                             + row.quality.readiness) / 3 for row in rows]),
        "Average attempts": _mean([row.attempts for row in rows]),
    }


def build_report(rows: list[EvalResult], total_cases: int) -> str:
    """Compare only cases finished by both versions, so the comparison stays fair."""
    by_version = {name: {r.case_id: r for r in rows if r.version == name} for name in VERSIONS}
    shared = [case_id for case_id in by_version["v1"] if case_id in by_version["v2"]]
    paired = {name: [found[c] for c in shared] for name, found in by_version.items()}
    models = sorted({row.model for row in rows})
    lines = ["# Evaluation report", "", f"Model: {', '.join(models)}  ",
             f"Cases completed by both versions: {len(shared)} of {total_cases}", ""]
    if "offline" in models:
        lines += ["> **Pipeline check only.** The offline model follows fixed rules and copies "
                  "facts word for word. These numbers do not measure Gemini.", ""]
    lines += ["- v1: BM25 search, one attempt",
              "- v2: hybrid search with reranking, up to three attempts", "",
              "| Metric | v1 | v2 | Change |", "|---|---:|---:|---:|"]
    v1, v2 = summarize(paired["v1"]), summarize(paired["v2"])
    # An unfinished resume has no grade, so quality uses only cases graded for both versions.
    graded = [c for c in shared if by_version["v1"][c].quality and by_version["v2"][c].quality]
    for name, summary in (("v1", v1), ("v2", v2)):
        summary[QUALITY] = summarize([by_version[name][c] for c in graded])[QUALITY]
    for metric in v1:
        a, b = v1[metric], v2[metric]
        if a is None or b is None:
            lines.append(f"| {metric} | n/a | n/a | n/a |")
        else:
            lines.append(f"| {metric} | {a:.3f} | {b:.3f} | {b - a:+.3f} |")
    lines += ["", f"Quality covers the {len(graded)} cases graded for both versions."]
    lines += ["", "## Cases with a failure", ""]
    failed = [row for name in VERSIONS for row in paired[name] if row.failures]
    lines += [f"- `{r.case_id}` ({r.version}): {', '.join(r.failures)}" for r in failed] or ["None"]
    counts = Counter((r.version, f) for r in failed for f in r.failures)
    if counts:
        lines += ["", "Totals: " + "; ".join(
            f"{version} {name} {n}" for (version, name), n in sorted(counts.items()))]
    return "\n".join(lines) + "\n"

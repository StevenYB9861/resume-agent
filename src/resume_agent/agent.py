"""The bounded plan, execute, verify loop."""

import warnings
from pathlib import Path

from .llm import ModelOutputError
from .render import render_latex
from .retrieval import Retriever
from .schemas import AgentState, Profile, Record, ValidationIssue, ValidationReport
from .validation import validate_draft

EVIDENCE_LIMIT = 4
MAX_ATTEMPTS = 3


def retrieve_evidence(retriever: Retriever, query: str, mode: str = "hybrid") -> list[Record]:
    if mode == "bm25":
        ids = retriever.lexical(query)
    elif mode == "hybrid":
        candidates = retriever.hybrid(query)
        records = [retriever.records[source_id] for source_id in candidates]
        try:
            ids = retriever.model.rerank(query, records)
            if len(ids) != len(set(ids)) or not set(ids) <= set(candidates):
                raise ModelOutputError("Reranker returned repeated or unknown IDs.")
        except ModelOutputError as exc:
            warnings.warn(f"Reranking failed, so hybrid order is used: {exc}")
            ids = candidates
    else:
        raise ValueError(f"Unknown retrieval mode: {mode}")
    return [retriever.records[source_id] for source_id in ids[:EVIDENCE_LIMIT]]


def verify(model, draft, requirements, evidence, profile) -> ValidationReport:
    """Hard checks come first. The model's review can add problems but never waive one."""
    report = validate_draft(draft, evidence, profile)
    if not report.valid:
        return report
    review = model.review(draft, requirements, evidence)
    if not review.valid and not review.issues:
        review.issues.append(ValidationIssue(
            issue_type="JD_MATCH", message="Use stronger evidence for this job."))
    return review


def run_agent(
    job: str,
    profile: Profile,
    retriever: Retriever,
    output_path: str | Path,
    mode: str = "hybrid",
    max_attempts: int = MAX_ATTEMPTS,
) -> AgentState:
    if not job.strip():
        raise ValueError("The job description is empty.")
    model = retriever.model
    state = AgentState(job_description=job)

    # Plan
    state.requirements = model.extract_requirements(job)

    # Execute
    evidence = retrieve_evidence(retriever, state.requirements.as_query(), mode)
    state.retrieved_source_ids = [record.source_id for record in evidence]
    if not evidence:
        state.status = "HALTED_NO_EVIDENCE"
        return state

    for attempt in range(1, max_attempts + 1):
        state.attempts = attempt
        feedback = state.feedback_history[-1] if state.feedback_history else None
        try:
            draft = model.write_resume(profile, job, evidence, feedback)
            state.candidate_resume = draft
            # Verify
            report = verify(model, draft, state.requirements, evidence, profile)
        except ModelOutputError as exc:
            report = ValidationReport(valid=False, issues=[
                ValidationIssue(issue_type="SCHEMA", message=str(exc))])
        if report.valid:
            path = Path(output_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(render_latex(profile, draft), encoding="utf-8")
            state.export_path = str(path)
            state.status = "COMPLETED"
            return state
        # Replan: the next attempt sees exactly what was wrong.
        state.feedback_history.append(report)

    state.status = "HALTED_MAX_ATTEMPTS"
    return state

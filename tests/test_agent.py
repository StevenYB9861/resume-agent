import json
from types import SimpleNamespace

import pytest
from google.genai import errors

from resume_agent.agent import retrieve_evidence, run_agent
from resume_agent.cli import main
from resume_agent.evaluation import (
    build_report, load_benchmark_inputs, load_cases, run_case,
)
from resume_agent.llm import EMBEDDING_DIM, GeminiModel, ModelOutputError, OfflineModel
from resume_agent.render import latex_escape, render_latex
from resume_agent.retrieval import BM25Index, Retriever, reciprocal_rank_fusion
from resume_agent.schemas import QualityGrade, RerankResult, ValidationReport
from resume_agent.validation import validate_draft

PROFILE, RECORDS = load_benchmark_inputs()
JOB = "Backend intern using Python, FastAPI, PostgreSQL, REST APIs, and tests."


@pytest.fixture
def draft():
    return OfflineModel().write_resume(PROFILE, JOB, RECORDS[:3], None)


def messages(draft, evidence=RECORDS):
    return [issue.message for issue in validate_draft(draft, evidence, PROFILE).issues]


# Validation

def test_verbatim_draft_is_valid(draft):
    assert messages(draft) == []


@pytest.mark.parametrize("text, problem", [
    ("Reduced latency by 40%.", "Unsupported number: 40"),
    # 8 is part of 18 in the source, which a substring check would accept.
    ("Built 8 endpoints.", "Unsupported number: 8"),
    ("Deployed services on Kubernetes.", "Unsupported technology: Kubernetes"),
    # React is real, but it belongs to a different record.
    ("Built a React dashboard.", "Unsupported technology: React"),
    ("Wrote services in Go.", "Unsupported technology: Go"),
])
def test_unsupported_bullet_claims_are_caught(draft, text, problem):
    draft.selected_experiences[0].bullets[0].text = text
    assert problem in messages(draft)


def test_ordinary_word_go_and_supported_sql_are_allowed(draft):
    draft.selected_experiences[0].bullets[0].text = "Batched SQL writes to go from 18 to 11 minutes."
    assert messages(draft) == []


def test_summary_and_skills_are_checked(draft):
    draft.professional_summary = "Engineer with 10 years of experience."
    draft.skills.append("Rust")
    found = messages(draft)
    assert "Summary: Unsupported number: 10" in found
    assert "Skill is not listed in any retrieved record: Rust" in found


def test_changed_metadata_unknown_repeated_and_misplaced_records(draft):
    first = draft.selected_experiences[0]
    first.title = "Senior Engineer"
    draft.selected_projects.append(draft.selected_experiences[1].model_copy(deep=True))
    assert "Copy title exactly: Software Engineering Intern" in messages(draft)
    assert "This record is used more than once." in messages(draft)
    first.source_id = "exp-999"
    assert "Unknown or unretrieved source_id." in messages(draft)
    draft.selected_projects = [draft.selected_experiences.pop(1)]
    assert "Wrong section for category experience: selected_projects." in messages(draft)


def test_empty_and_oversized_drafts_are_rejected(draft):
    big = draft.model_copy(update={"selected_experiences": draft.entries * 2})
    empty = draft.model_copy(update={"selected_experiences": [], "selected_projects": []})
    assert "Select at most 3 verified records." in messages(big)
    assert "Select at least one verified record." in messages(empty)


# Retrieval

def test_bm25_prefers_rare_terms_and_ignores_filler():
    index = BM25Index(["python python tests", "python roadmap", "events"])
    assert index.score("roadmap", 1) > index.score("python", 1) > 0
    assert index.score("the intern role and", 0) == 0


def test_rank_fusion_rewards_agreement():
    assert reciprocal_rank_fusion([["a", "b", "c"], ["b", "a"]]) == ["a", "b", "c"]


def test_bad_reranker_output_falls_back_to_hybrid_order():
    model = OfflineModel()
    model.rerank = lambda query, records: ["made-up"]
    with pytest.warns(UserWarning, match="Reranking failed"):
        assert len(retrieve_evidence(Retriever(RECORDS, model), JOB)) == 4


def test_duplicate_ids_are_rejected():
    with pytest.raises(ValueError, match="unique"):
        Retriever([RECORDS[0], RECORDS[0]], OfflineModel())


# Agent loop

def test_agent_completes_and_exports(tmp_path):
    out = tmp_path / "new" / "resume.tex"
    state = run_agent(JOB, PROFILE, Retriever(RECORDS, OfflineModel(), use_context=True), out)
    assert state.status == "COMPLETED" and state.attempts == 1
    assert "exp-001" in state.candidate_resume.selected_ids
    assert "FastAPI" in out.read_text()


def test_feedback_reaches_the_next_attempt(tmp_path):
    seen = []

    class Learns(OfflineModel):
        def write_resume(self, profile, job, evidence, feedback):
            seen.append(feedback)
            if len(seen) == 1:
                raise ModelOutputError("not valid JSON")
            draft = super().write_resume(profile, job, evidence, feedback)
            if len(seen) == 2:
                draft.skills.append("Kubernetes")
            return draft

    state = run_agent(JOB, PROFILE, Retriever(RECORDS, Learns()), tmp_path / "r.tex")
    assert state.status == "COMPLETED" and state.attempts == 3
    assert seen[0] is None
    assert [seen[1].issues[0].issue_type, seen[2].issues[0].issue_type] == ["SCHEMA", "GROUNDING"]


def test_agent_stops_at_the_limit_without_exporting(tmp_path):
    class AlwaysInvents(OfflineModel):
        def write_resume(self, *args):
            draft = super().write_resume(*args)
            draft.entries[0].bullets[0].text = "Cut latency by 40% with Kubernetes."
            return draft

        def review(self, *args):
            raise AssertionError("A draft that fails hard checks must not reach the model review.")

    out = tmp_path / "r.tex"
    state = run_agent(JOB, PROFILE, Retriever(RECORDS, AlwaysInvents()), out, max_attempts=2)
    assert (state.status, state.attempts) == ("HALTED_MAX_ATTEMPTS", 2)
    assert not out.exists()


def test_rejected_review_blocks_export(tmp_path):
    model = OfflineModel()
    model.review = lambda *args: ValidationReport(valid=False)
    state = run_agent(JOB, PROFILE, Retriever(RECORDS, model), tmp_path / "r.tex")
    assert state.status == "HALTED_MAX_ATTEMPTS"
    assert state.feedback_history[0].issues


def test_agent_stops_when_nothing_is_relevant(tmp_path):
    state = run_agent("Pastry chef", PROFILE, Retriever(RECORDS, OfflineModel()), tmp_path / "r")
    assert state.status == "HALTED_NO_EVIDENCE" and state.attempts == 0


# Rendering

def test_latex_special_characters_are_escaped(draft):
    assert latex_escape("50% & $5_a\n\n{b}") == r"50\% \& \$5\_a \{b\}"
    tex = render_latex(PROFILE, draft)
    assert "Template author: Jake Gutierrez" in tex
    assert tex.count("{") - tex.count(r"\{") == tex.count("}") - tex.count(r"\}")
    assert tex.count(r"\begin{") == tex.count(r"\end{")


# Gemini adapter, using a fake client so no request is sent

def fake_gemini(replies, embeddings=None):
    calls = []

    def generate_content(**kwargs):
        calls.append(kwargs)
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return SimpleNamespace(text=reply)

    models = SimpleNamespace(
        generate_content=generate_content,
        embed_content=lambda **kwargs: SimpleNamespace(embeddings=embeddings))
    waits = []
    model = GeminiModel(SimpleNamespace(models=models), sleep=waits.append)
    return model, calls, waits


def api_error(code, message="busy"):
    return errors.APIError(code, {"error": {"code": code, "message": message, "status": "X"}})


def test_gemini_waits_out_a_rate_limit():
    model, calls, waits = fake_gemini([
        api_error(429, "Please retry in 16.9s."), RerankResult(source_ids=["a"]).model_dump_json()])
    assert model.rerank(JOB, RECORDS) == ["a"]
    assert len(calls) == 2 and 17.9 in [pytest.approx(wait) for wait in waits]


def test_gemini_does_not_retry_a_bad_key():
    model, calls, _ = fake_gemini([api_error(400)])
    with pytest.raises(errors.APIError):
        model.rerank(JOB, RECORDS)
    assert len(calls) == 1


def test_gemini_bad_output_is_reported():
    for reply in ("", "{}", "not json"):
        model, _, _ = fake_gemini([reply])
        with pytest.raises(ModelOutputError):
            model.rerank(JOB, RECORDS)
    model, _, _ = fake_gemini([], embeddings=[SimpleNamespace(values=[0.1] * (EMBEDDING_DIM - 1))])
    with pytest.raises(ModelOutputError):
        model.embed(["text"], "query")


def test_contact_details_are_not_sent_to_gemini(draft):
    model, calls, _ = fake_gemini([draft.model_dump_json()])
    assert model.write_resume(PROFILE, JOB, RECORDS, None) == draft
    sent = str(calls[0])
    for private in (PROFILE.name, PROFILE.email, PROFILE.phone, PROFILE.linkedin):
        assert private not in sent


# Benchmark and command line

def test_benchmark_labels_are_valid():
    cases = load_cases()
    known = {record.source_id for record in RECORDS}
    assert len({case.case_id for case in cases}) == 20
    assert all(set(case.expected_source_ids) <= known for case in cases)


def test_false_claim_fails_a_case():
    class Claims(OfflineModel):
        def write_resume(self, *args):
            draft = super().write_resume(*args)
            draft.professional_summary = "Kubernetes engineer."
            return draft

    case = next(c for c in load_cases() if c.case_id == "backend_001")
    case = case.model_copy(update={"unsupported_skills": ["Kubernetes"]})
    row = run_case(case, "v1", PROFILE, Retriever(RECORDS, Claims()))
    assert not row.task_success
    assert set(row.failures) == {"GROUNDING", "HALTED"}


def test_report_compares_only_shared_cases():
    retriever = Retriever(RECORDS, OfflineModel())
    cases = load_cases()[:2]
    rows = [run_case(cases[0], v, PROFILE, retriever) for v in ("v1", "v2")]
    rows.append(run_case(cases[1], "v1", PROFILE, retriever))
    report = build_report(rows, 20)
    assert "both versions: 1 of 20" in report
    assert "Pipeline check only" in report
    assert "| Model-graded quality (1-5) | n/a |" in report


def test_quality_ignores_cases_graded_for_only_one_version():
    retriever = Retriever(RECORDS, OfflineModel())
    good, bad = (QualityGrade(rationale="", relevance=n, specificity=n, readiness=n) for n in (5, 1))
    grades = {("a", "v1"): good, ("a", "v2"): good, ("b", "v1"): None, ("b", "v2"): bad}
    base = run_case(load_cases()[0], "v1", PROFILE, retriever)
    rows = [base.model_copy(update={"case_id": c, "version": v, "quality": q})
            for (c, v), q in grades.items()]
    assert "| Model-graded quality (1-5) | 5.000 | 5.000 | +0.000 |" in build_report(rows, 2)


def test_cli_evaluate_can_resume(tmp_path, capsys):
    command = ["evaluate", "--offline", "--cases", "backend_001", "--out", str(tmp_path)]
    assert main(command) == 0
    assert main(command) == 2
    assert "--resume" in capsys.readouterr().err
    assert main([*command, "--resume"]) == 0
    rows = (tmp_path / "results.jsonl").read_text().splitlines()
    assert [json.loads(row)["version"] for row in rows] == ["v1", "v2"]


def test_cli_explains_a_missing_key(monkeypatch, capsys):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert main(["evaluate"]) == 2
    assert "GEMINI_API_KEY" in capsys.readouterr().err

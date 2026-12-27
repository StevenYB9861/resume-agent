"""Command line: `resume-agent build` and `resume-agent evaluate`."""

import argparse
import json
import sys
from pathlib import Path

from pydantic import ValidationError

from .agent import run_agent
from .evaluation import (
    VERSIONS, EvalResult, build_report, load_benchmark_inputs, load_cases, run_case,
)
from .llm import GeminiModel, OfflineModel
from .retrieval import Retriever
from .schemas import Profile, Record


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def build(args) -> int:
    profile = Profile(**_read_json(args.profile))
    records = [Record(**record) for record in _read_json(args.experience)]
    model = OfflineModel() if args.offline else GeminiModel()
    retriever = Retriever(records, model, use_context=args.context)
    state = run_agent(args.job.read_text(encoding="utf-8"), profile, retriever, args.out)

    print(f"Status: {state.status} after {state.attempts} attempt(s)")
    print(f"Records considered: {', '.join(state.retrieved_source_ids) or 'none'}")
    if state.status == "COMPLETED":
        print(f"Records used: {', '.join(state.candidate_resume.selected_ids)}")
        print(f"Resume: {state.export_path}")
        return 0
    if state.feedback_history:
        print("Problems in the last draft:")
        for issue in state.feedback_history[-1].issues:
            print(f"- {issue.issue_type}: {issue.message}")
    print("No resume was written.")
    return 1


def evaluate(args) -> int:
    cases = load_cases()
    chosen = [case for case in cases if not args.cases or case.case_id in args.cases]
    unknown = set(args.cases or []) - {case.case_id for case in cases}
    if unknown:
        raise ValueError(f"Unknown case IDs: {', '.join(sorted(unknown))}")
    model = OfflineModel() if args.offline else GeminiModel()
    profile, records = load_benchmark_inputs()
    retriever = Retriever(records, model)

    args.out.mkdir(parents=True, exist_ok=True)
    results_path = args.out / "results.jsonl"
    rows: list[EvalResult] = []
    if results_path.exists():
        if not args.resume:
            raise ValueError(f"{results_path} exists. Add --resume, or choose another --out.")
        rows = [EvalResult.model_validate_json(line)
                for line in results_path.read_text(encoding="utf-8").splitlines() if line]
        if any(row.model != model.name for row in rows):
            raise ValueError("Saved results came from a different model. Choose another --out.")
    done = {(row.case_id, row.version) for row in rows}

    stopped = None
    with results_path.open("a", encoding="utf-8") as saved:
        for case in chosen:
            for version in VERSIONS:
                if (case.case_id, version) in done or stopped:
                    continue
                try:
                    row = run_case(case, version, profile, retriever)
                except Exception as exc:  # keep finished rows, for example when a quota runs out
                    stopped = f"Stopped at {case.case_id} {version}: {type(exc).__name__}: {exc}"
                    continue
                rows.append(row)
                saved.write(row.model_dump_json() + "\n")
                saved.flush()
                outcome = "ok" if row.task_success else ", ".join(row.failures)
                print(f"{case.case_id:15} {version}  {row.status:20} {outcome}")
    if stopped:
        print(f"{stopped[:400]}\nRun again with --resume to continue.", file=sys.stderr)
    if rows:
        report = args.out / "report.md"
        report.write_text(build_report(rows, len(cases)), encoding="utf-8")
        print(f"Report: {report}")
    return 1 if stopped else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="resume-agent", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    one = commands.add_parser("build", help="write a tailored resume for one job")
    one.add_argument("--job", type=Path, required=True, help="text file with the job description")
    one.add_argument("--profile", type=Path, required=True, help="contact details and education")
    one.add_argument("--experience", type=Path, required=True, help="your verified records")
    one.add_argument("--out", type=Path, default=Path("output/resume.tex"))
    one.add_argument("--context", action="store_true", help="add generated search context")
    one.add_argument("--offline", action="store_true", help="use the rule-based demo model")
    one.set_defaults(run=build)

    many = commands.add_parser("evaluate", help="compare v1 and v2 on the 20-case benchmark")
    many.add_argument("--cases", nargs="*", metavar="ID", help="run only these cases")
    many.add_argument("--out", type=Path, default=Path("output/evaluation"))
    many.add_argument("--resume", action="store_true", help="continue an interrupted run")
    many.add_argument("--offline", action="store_true", help="use the rule-based demo model")
    many.set_defaults(run=evaluate)

    args = parser.parse_args(argv)
    try:
        return args.run(args)
    except (OSError, RuntimeError, ValidationError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

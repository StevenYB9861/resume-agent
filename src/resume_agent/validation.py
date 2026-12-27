"""Deterministic checks that a draft claims nothing its cited records don't support."""

import re

from .schemas import Profile, Record, ResumeDraft, ValidationIssue, ValidationReport

MAX_RECORDS = 3
NUMBER_PATTERN = re.compile(r"\d[\d,]*(?:\.\d+)?")

# Technologies worth catching when a model adds them without evidence.
TECHNOLOGIES = (
    "AWS", "Azure", "Django", "Docker", "Excel", "FastAPI", "Figma", "Flask", "GCP", "Git",
    "GraphQL", "Java", "JavaScript", "Kafka", "Kubernetes", "MongoDB", "MySQL", "Node.js",
    "NumPy", "pandas", "PostgreSQL", "Power BI", "pytest", "Python", "PyTorch", "React",
    "Redis", "Ruby", "Rust", "scikit-learn", "Spark", "SQL", "Tableau", "TensorFlow",
    "Terraform", "TypeScript",
)


def numbers_in(text: str) -> set[str]:
    """Whole numbers only, so a claimed '4' is not excused by a source '14,000'."""
    return {match.replace(",", "").rstrip(".") for match in NUMBER_PATTERN.findall(text)}


def mentions(term: str, text: str) -> bool:
    # "Go" is also an ordinary word, so it only counts when capitalized.
    flags = 0 if term == "Go" else re.IGNORECASE
    return re.search(rf"(?<![\w.]){re.escape(term)}(?!\w)", text, flags) is not None


def unsupported_technologies(text: str, evidence_text: str) -> list[str]:
    evidence = evidence_text
    if mentions("PostgreSQL", evidence) or mentions("MySQL", evidence):
        evidence += " SQL"
    return [
        name for name in (*TECHNOLOGIES, "Go")
        if mentions(name, text) and not mentions(name, evidence)
    ]


def claim_problems(text: str, evidence_text: str) -> list[str]:
    problems = [
        f"Unsupported number: {number}"
        for number in sorted(numbers_in(text) - numbers_in(evidence_text))
    ]
    problems += [
        f"Unsupported technology: {name}"
        for name in unsupported_technologies(text, evidence_text)
    ]
    return problems


def validate_draft(
    draft: ResumeDraft, evidence: list[Record], profile: Profile
) -> ValidationReport:
    issues: list[ValidationIssue] = []

    def add(kind, message, source_id=None):
        issues.append(ValidationIssue(issue_type=kind, message=message, source_id=source_id))

    index = {record.source_id: record for record in evidence}
    if not draft.entries:
        add("POLICY", "Select at least one verified record.")
    if len(draft.entries) > MAX_RECORDS:
        add("POLICY", f"Select at most {MAX_RECORDS} verified records.")

    seen: set[str] = set()
    for section, entries in (
        ("experiences", draft.selected_experiences), ("projects", draft.selected_projects)
    ):
        for entry in entries:
            sid = entry.source_id
            if sid in seen:
                add("SOURCE", "This record is used more than once.", sid)
                continue
            seen.add(sid)
            record = index.get(sid)
            if record is None:
                add("SOURCE", "Unknown or unretrieved source_id.", sid)
                continue
            for field in ("title", "organization", "location", "dates"):
                if getattr(entry, field) != getattr(record, field):
                    add("SOURCE", f"Copy {field} exactly: {getattr(record, field)}", sid)
            if (record.category == "project") != (section == "projects"):
                add("POLICY", f"Wrong section for category {record.category}: selected_{section}.", sid)
            for bullet in entry.bullets:
                if bullet.source_id != sid:
                    add("SOURCE", f"A bullet cites {bullet.source_id} instead of {sid}.", sid)
                # Each bullet is checked against its own record, not the whole pool.
                for problem in claim_problems(bullet.text, record.as_text()):
                    add("GROUNDING", problem, sid)

    evidence_text = "\n".join(record.as_text() for record in evidence)
    allowed_skills = {skill.lower() for record in evidence for skill in record.skills}
    for skill in draft.skills:
        if skill.lower() not in allowed_skills:
            add("GROUNDING", f"Skill is not listed in any retrieved record: {skill}")
    background = f"{evidence_text}\n{profile.education.model_dump_json()}"
    for problem in claim_problems(draft.professional_summary, background):
        add("GROUNDING", f"Summary: {problem}")

    return ValidationReport(valid=not issues, issues=issues)

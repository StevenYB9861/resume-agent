"""Typed contracts shared by every part of the agent."""

from typing import Literal

from pydantic import BaseModel, Field


class Record(BaseModel):
    """One verified experience. Its facts are the only source of resume claims."""

    source_id: str
    category: Literal["experience", "project", "leadership"]
    title: str
    organization: str
    location: str
    dates: str
    skills: list[str]
    facts: list[str] = Field(min_length=1)

    def as_text(self) -> str:
        return "\n".join([
            f"source_id: {self.source_id}",
            f"category: {self.category}",
            f"title: {self.title}",
            f"organization: {self.organization}",
            f"dates: {self.dates}",
            f"skills: {', '.join(self.skills)}",
            "facts:",
            *[f"- {fact}" for fact in self.facts],
        ])


class Education(BaseModel):
    school: str
    location: str
    degree: str
    dates: str


class Profile(BaseModel):
    name: str
    email: str
    phone: str
    linkedin: str
    github: str
    education: Education


class JobRequirements(BaseModel):
    role: str
    required_skills: list[str]
    preferred_skills: list[str]
    responsibilities: list[str]

    def as_query(self) -> str:
        return " ".join([
            self.role, *self.required_skills, *self.preferred_skills, *self.responsibilities,
        ])


class ResumeBullet(BaseModel):
    text: str = Field(description="Concise resume bullet grounded in the cited source")
    source_id: str = Field(description="ID of the record supporting this bullet")


class ResumeEntry(BaseModel):
    title: str
    organization: str
    location: str
    dates: str
    source_id: str
    relevance_reason: str
    bullets: list[ResumeBullet] = Field(min_length=1, max_length=3)


class ResumeDraft(BaseModel):
    professional_summary: str
    skills: list[str]
    selected_experiences: list[ResumeEntry]
    selected_projects: list[ResumeEntry]

    @property
    def entries(self) -> list[ResumeEntry]:
        return [*self.selected_experiences, *self.selected_projects]

    @property
    def selected_ids(self) -> list[str]:
        return [entry.source_id for entry in self.entries]

    def visible_text(self) -> str:
        """Only the generated text that a reader of the resume would see."""
        return "\n".join([
            self.professional_summary,
            ", ".join(self.skills),
            *[bullet.text for entry in self.entries for bullet in entry.bullets],
        ])


class RerankResult(BaseModel):
    source_ids: list[str] = Field(
        description="Relevant candidate IDs, best first. Empty if no candidate is relevant."
    )


class ChunkContext(BaseModel):
    context: str = Field(min_length=1, description="Brief retrieval context for this record")


class ValidationIssue(BaseModel):
    issue_type: Literal["SCHEMA", "SOURCE", "GROUNDING", "JD_MATCH", "POLICY"]
    message: str
    source_id: str | None = None


class ValidationReport(BaseModel):
    valid: bool
    issues: list[ValidationIssue] = Field(default_factory=list)


class QualityGrade(BaseModel):
    rationale: str
    relevance: int = Field(ge=1, le=5)
    specificity: int = Field(ge=1, le=5)
    readiness: int = Field(ge=1, le=5)


AgentStatus = Literal["RUNNING", "COMPLETED", "HALTED_MAX_ATTEMPTS", "HALTED_NO_EVIDENCE"]


class AgentState(BaseModel):
    """What actually happened during a run, owned by the application, not the model."""

    job_description: str
    requirements: JobRequirements | None = None
    retrieved_source_ids: list[str] = Field(default_factory=list)
    candidate_resume: ResumeDraft | None = None
    feedback_history: list[ValidationReport] = Field(default_factory=list)
    attempts: int = 0
    status: AgentStatus = "RUNNING"
    export_path: str | None = None

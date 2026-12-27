"""Turn a validated draft into LaTeX. The language model never writes LaTeX itself."""

from importlib.resources import files

from .schemas import Profile, ResumeDraft

ESCAPES = {
    "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
    "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
}


def latex_escape(value: str) -> str:
    # Newlines become spaces: a line break inside a macro argument can end the paragraph.
    return "".join(ESCAPES.get(char, char) for char in " ".join(str(value).split()))


def _bullets(entry) -> list[str]:
    return [
        r"\resumeItemListStart",
        *[rf"\resumeItem{{{latex_escape(bullet.text)}}}" for bullet in entry.bullets],
        r"\resumeItemListEnd",
    ]


def render_latex(profile: Profile, draft: ResumeDraft) -> str:
    esc = latex_escape
    contact = " $|$ ".join(
        esc(value) for value in (profile.phone, profile.email, profile.linkedin, profile.github)
    )
    lines = [
        files("resume_agent").joinpath("data/preamble.tex").read_text(encoding="utf-8"),
        r"\begin{document}", r"\begin{center}",
        rf"\textbf{{\Huge \scshape {esc(profile.name)}}} \\ \vspace{{1pt}}",
        rf"\small {contact}", r"\end{center}",
        r"\section{Professional Summary}", rf"\small {esc(draft.professional_summary)}",
    ]
    if draft.selected_experiences:
        lines += [r"\section{Experience}", r"\resumeSubHeadingListStart"]
        for entry in draft.selected_experiences:
            lines += [
                f"% source_id: {esc(entry.source_id)}",
                rf"\resumeSubheading{{{esc(entry.title)}}}{{{esc(entry.dates)}}}"
                rf"{{{esc(entry.organization)}}}{{{esc(entry.location)}}}",
                *_bullets(entry),
            ]
        lines.append(r"\resumeSubHeadingListEnd")
    if draft.selected_projects:
        lines += [r"\section{Projects}", r"\resumeSubHeadingListStart"]
        for entry in draft.selected_projects:
            heading = rf"\textbf{{{esc(entry.title)}}} $|$ \emph{{{esc(entry.organization)}}}"
            lines += [
                f"% source_id: {esc(entry.source_id)}",
                rf"\resumeProjectHeading{{{heading}}}{{{esc(entry.dates)}}}",
                *_bullets(entry),
            ]
        lines.append(r"\resumeSubHeadingListEnd")
    education = profile.education
    lines += [
        r"\section{Education}", r"\resumeSubHeadingListStart",
        rf"\resumeSubheading{{{esc(education.school)}}}{{{esc(education.location)}}}"
        rf"{{{esc(education.degree)}}}{{{esc(education.dates)}}}",
        r"\resumeSubHeadingListEnd",
    ]
    if draft.skills:
        lines += [
            r"\section{Technical Skills}", r"\begin{itemize}[leftmargin=0.15in, label={}]",
            rf"\small{{\item{{\textbf{{Skills}}{{: {esc(', '.join(draft.skills))}}}}}}}",
            r"\end{itemize}",
        ]
    lines.append(r"\end{document}")
    return "\n".join(lines) + "\n"

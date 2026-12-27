# Resume Agent

Tailors a resume to a job description using only experience you have already verified. If a draft
claims a number, skill or technology your records don't support, the agent rejects it, tells the
model what was wrong and tries again. If it still can't produce a supported draft, it stops and
writes nothing.

![tests](https://github.com/StevenYB9861/resume-agent/actions/workflows/tests.yml/badge.svg)

## How it works

1. **Plan:** pull the role, skills and responsibilities out of the job description.
2. **Retrieve:** search your records by meaning (Gemini embeddings) and by exact terms (BM25),
   merge the two rankings, then have Gemini rerank them. If nothing is relevant, stop.
3. **Write:** Gemini drafts a structured resume from the retrieved records.
4. **Verify:** code checks every bullet against the record it cites. Only a draft that passes goes
   to a second model review, which can reject it but can't overrule the code.
5. **Retry or export:** problems go back to the writer, for up to three attempts. A valid draft
   becomes LaTeX through a fixed template, so the model never writes LaTeX.

## Try it without an API key

```bash
git clone https://github.com/StevenYB9861/resume-agent.git
cd resume-agent
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

resume-agent build --offline --job examples/job.txt \
  --profile examples/profile.json --experience examples/experience.json
```

`--offline` swaps Gemini for simple rules that copy facts word for word. It shows the whole
pipeline, but not the quality of the writing. The person in `examples/` is fictional.

## Use it with Gemini

Get a key from [Google AI Studio](https://aistudio.google.com/apikey), then set it for the current
terminal session. This prompt keeps it out of your shell history:

```bash
read -rs GEMINI_API_KEY && export GEMINI_API_KEY
```

Copy the two example JSON files into `private/`, which Git ignores, and replace them with your own
details. Then run the same `build` command without `--offline`. Compile `output/resume.tex` with
Overleaf or any LaTeX install.

Your records and the job description are sent to Google. Your name, email, phone and links are not;
they are added on your computer.

## Evaluation

```bash
resume-agent evaluate
```

This runs two versions of the agent on the same 20 job descriptions:

- **v1:** BM25 search and one attempt
- **v2:** hybrid search with reranking and up to three attempts

Results are saved after each case, so `--resume` can continue after a rate limit or quota stop.

### Results

One run with `gemini-3.5-flash-lite`, December 2026:

| | v1 | v2 |
|---|---:|---:|
| Jobs completed correctly | 17 of 20 | **19 of 20** |
| Expected records found in the top 3 | 87% | **100%** |
| Bullets that passed the claim checks | 100% | 100% |
| Model-graded quality (1 to 5) | **4.20** | 4.09 |

**v2 is better at finding the right experience.** It fixed two jobs that v1 got wrong because the
posting used different words, such as "typed user interfaces" for React and TypeScript.

**But its resumes can be too thin.** The reranker keeps only the closest matches, so 13 of the 18
resumes graded for both versions used a single record, compared with 9 for v1. Where v2 used fewer
records than v1, average quality fell from 4.72 to 4.17. In the other 12 cases it was about the
same (3.94 and 4.06).

**Next step:** let v2 add a second or third relevant record when it has room, then rerun the
benchmark.

A two-job difference in one run is encouraging, not conclusive. See the
[full report](results/gemini-3.5-flash-lite/report.md) and
[case-by-case results](results/gemini-3.5-flash-lite/results.jsonl).

The offline version runs on every push to check that the pipeline works. Its scores don't measure
Gemini.

## Limits

- The checks catch unsupported numbers, skills, listed technologies, job titles and dates. They
  can't catch every exaggeration. In one test, the grader flagged "strong UI engineering
  experience" in a summary that had passed. Read the result before you send it.
- The benchmark is small: 20 short job descriptions and one fictional student.
- The model that writes the resume also grades its quality, so treat that score as a rough signal.

## Credits

Based on the Fall 2026 Resume Builder lessons from Scope at USC, used with permission. The
lessons provided the core design, sample data and benchmark cases. This repository turns the
notebook into an installable tool and adds:

- stricter claim checks: each bullet against its own record, whole numbers, and the summary and skills
- a stop when no record is relevant
- rate-limit handling and resumable evaluation
- an offline mode, a command line and tests

The LaTeX template is [Jake's Resume](https://github.com/jakegut/resume) by Jake Gutierrez, under
the [MIT License](THIRD_PARTY_LICENSES.md).

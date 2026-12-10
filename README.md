---
title: Resume Scorer
emoji: 📄
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 6.33.0
app_file: app.py
pinned: false
short_description: Score your resume against a job and see what's missing
---
# Resume Scorer

Score your resume against a job description and see which requirements it misses. Also works as an MCP tool, so AI agents can rank job postings by fit.

**Live demo:** [huggingface.co/spaces/JustinSu11/Resume-Scorer](https://huggingface.co/spaces/JustinSu11/Resume-Scorer)

## What it does

- **Check one job:** upload a resume PDF, paste a job description, get a match score and a table of missing requirements, each with your closest resume bullet.
- **Rank jobs:** send resume text plus up to 25 job descriptions and get them back sorted by fit, with the top 3 gaps for each.
- **MCP server:** both functions are exposed as tools any MCP client (Claude, Cursor, etc.) can call.

## How it works

1. **Parse:** `pypdf` extracts the resume text.
2. **Chunk:** the resume is split into bullets and the job description into requirements; fragments under 4 words (headers, dates) are dropped.
3. **Embed:** each chunk becomes a 384-dimensional vector with `sentence-transformers` (`all-MiniLM-L6-v2`).
4. **Match:** cosine similarity builds a requirements x bullets grid. Each requirement keeps its best-matching bullet; the score is the mean of those best matches x 100 (requirement coverage).
5. **Gaps:** requirements whose best match is under 0.45 are reported as missing.

`rank_jobs` encodes the resume once and all job chunks in a single batch, then slices the results back per job.

## Results

Tested on a fictional resume against 6 real job postings (3 entry-level SWE roles that fit, 3 unrelated roles). Fixtures and sources are in `tests/fixtures/`.

| Job posting | Fit | Embedding score | TF-IDF baseline |
| --- | --- | --- | --- |
| OpenAI, SWE Applied Emerging Talent | good | 40.7 | 8.2 |
| Encord, Associate SWE | good | 39.2 | 5.1 |
| Grammarly, SWE Early Career | good | 37.3 | 7.6 |
| Openly, Staff Accountant | bad | 28.0 | 2.4 |
| Boise State, Registered Nurse | bad | 27.9 | 2.2 |
| GHJ, Staff Accountant | bad | 27.2 | 3.0 |

Both methods rank every good fit above every bad fit on this small set. Embeddings separate the groups by a wider margin (9.3 points vs 2.1) and match meaning rather than exact words, so "built REST APIs" counts toward "backend services." Six examples is a sanity check, not a benchmark.

**Reading the score:** it is relative. MiniLM similarities rarely exceed 0.6, so strong matches land around 35 to 45. Use it to compare jobs, not as a percentage. The 0.45 gap threshold was tuned by eye.

## Use it from your agent (MCP)

Add this URL as a custom MCP connector in your client:

```
https://justinsu11-resume-scorer.hf.space/gradio_api/mcp/
```

Tools:

- `analyze(pdf_path, job_desc)`: score one resume PDF against one job description.
- `rank_jobs(resume_text, job_descs)`: rank up to 25 job descriptions, passed as one string with a line of `---` between each; returns `job_index`, `score`, `top_gaps`, best fit first.

The Space runs on Hugging Face ZeroGPU, so each caller gets a daily GPU quota (about 2 minutes logged out, 5 minutes with a free HF account). One call takes about a second; a 25-job ranking takes a few. Connecting with an HF token gives you the higher quota. The first call after the Space has been idle may take 30+ seconds while it wakes up.

## Run locally

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows; use source .venv/bin/activate on macOS/Linux
pip install -r requirements.txt
python app.py                   # UI at http://127.0.0.1:7860, MCP at /gradio_api/mcp/
```

Requires Python 3.10.1+ (3.12 recommended).

## Tests

```bash
python -m pytest -s
```

13 tests cover parsing, chunking, the TF-IDF baseline, scoring, gap detection, and that `rank_jobs` returns every job sorted with good fits on top and scores identical to the single-job path.

## Privacy

Uploaded resumes and job descriptions are processed in memory and not stored. Flagging is disabled and inputs are not logged. The test resume is fictional.

## Limitations

- Scores measure skill coverage only. They don't judge seniority, years of experience, or location.
- Two-column or scanned (image-only) PDFs may extract poorly or not at all.
- The gap threshold and score scale are not calibrated against hiring outcomes.

## Tech stack

Python, sentence-transformers, PyTorch, scikit-learn, pypdf, pandas, Gradio (UI and MCP server), Hugging Face Spaces (ZeroGPU), pytest.

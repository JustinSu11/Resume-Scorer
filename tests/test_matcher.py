from matcher import extract_text, to_chunks, tfidf_score, match, gaps, score_text, rank_jobs
from pathlib import Path
import pytest

FIXTURES = Path(__file__).parent / "fixtures"

GOOD_JDS = sorted(FIXTURES.glob("jd_good_*.txt"))
BAD_JDS = sorted(FIXTURES.glob("jd_bad_*.txt"))


@pytest.fixture(scope="module")
def resume_text():
    return extract_text(FIXTURES / "sample_resume.pdf")


@pytest.fixture(scope="module")
def resume_chunks(resume_text):
    return to_chunks(resume_text)

def score_jd(resume_chunks, jd_path):
    jd_chunks = to_chunks(jd_path.read_text(encoding="utf-8"))
    score, _, _ = match(resume_chunks, jd_chunks)
    return score

def test_extract_text_returns_text(resume_text):
    assert isinstance(resume_text, str)
    assert "Jane Doe" in resume_text


def test_to_chunks_drops_short_pieces():
    text = "Skills\n\nBuilt REST APIs with Flask and Postgres\n2024 - Present"
    assert to_chunks(text) == ["Built REST APIs with Flask and Postgres"]


def test_to_chunks_keeps_hyphenated_words():
    assert to_chunks("Built full-stack apps with React") == ["Built full-stack apps with React"]


def test_tfidf_returns_float_between_0_and_1():
    score = tfidf_score("python apis", "python apis")
    assert isinstance(score, float)
    assert 0.0 <= score <= 1.0001


def test_match_shapes(resume_chunks):
    jd_chunks = to_chunks((FIXTURES / "jd_good_openai.txt").read_text(encoding="utf-8"))
    score, best_matches, idx = match(resume_chunks, jd_chunks)
    assert 0 <= score <= 100
    assert len(best_matches) == len(jd_chunks)
    assert len(idx) == len(jd_chunks)
    assert all(0 <= i < len(resume_chunks) for i in idx)


def test_gaps_flags_unrelated_requirement(resume_chunks):
    jd_chunks = ["Administer medications to patients and monitor side effects"]
    _, best_matches, idx = match(resume_chunks, jd_chunks)
    rows = gaps(jd_chunks, resume_chunks, best_matches, idx)
    assert len(rows) == 1
    assert rows[0]["requirement"] == jd_chunks[0]


def test_good_fits_beat_bad_fits(resume_chunks):
    good = {p.name: score_jd(resume_chunks, p) for p in GOOD_JDS}
    bad = {p.name: score_jd(resume_chunks, p) for p in BAD_JDS}
    print("\nGOOD:", {k: round(v, 1) for k, v in good.items()})
    print("BAD: ", {k: round(v, 1) for k, v in bad.items()})
    assert min(good.values()) > max(bad.values())


def read_jd(path):
    return path.read_text(encoding="utf-8")


def test_score_text_returns_score_and_gaps(resume_text):
    result = score_text(resume_text, read_jd(FIXTURES / "jd_good_openai.txt"))
    assert set(result) == {"score", "gaps"}
    assert 0 <= result["score"] <= 100
    assert isinstance(result["gaps"], list)


def test_score_text_matches_match(resume_text, resume_chunks):
    jd = read_jd(FIXTURES / "jd_good_openai.txt")
    expected = score_jd(resume_chunks, FIXTURES / "jd_good_openai.txt")
    assert score_text(resume_text, jd)["score"] == pytest.approx(expected, abs=0.1)


def test_score_text_rejects_empty_input(resume_text):
    with pytest.raises(ValueError):
        score_text(resume_text, "")


def test_rank_jobs_returns_every_job_sorted(resume_text):
    jds = [read_jd(p) for p in GOOD_JDS + BAD_JDS]
    results = rank_jobs(resume_text, jds)
    assert len(results) == len(jds)
    scores = [r["score"] for r in results]
    assert scores == sorted(scores, reverse=True)
    assert all(set(r) == {"job_index", "score", "top_gaps"} for r in results)


def test_rank_jobs_puts_good_fits_on_top(resume_text):
    jds = [read_jd(p) for p in GOOD_JDS + BAD_JDS]
    results = rank_jobs(resume_text, jds)
    top_indexes = {r["job_index"] for r in results[: len(GOOD_JDS)]}
    assert top_indexes == set(range(len(GOOD_JDS)))


def test_rank_jobs_matches_score_text(resume_text):
    jds = [read_jd(p) for p in GOOD_JDS + BAD_JDS]
    batched = {r["job_index"]: r["score"] for r in rank_jobs(resume_text, jds)}
    for i, jd in enumerate(jds):
        assert batched[i] == pytest.approx(score_text(resume_text, jd)["score"], abs=0.1)

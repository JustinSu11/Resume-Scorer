from matcher import extract_text, to_chunks, tfidf_score, match, gaps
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
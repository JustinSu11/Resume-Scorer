from pypdf import PdfReader
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer, util

model = SentenceTransformer("all-MiniLM-L6-v2")

def extract_text(pdf_path) -> str:
    reader = PdfReader(pdf_path)
    if len(reader.pages) > 2:
        raise ValueError(f"Resume is {len(reader.pages)} pages, max is 2")
    resume_text = ""
    for page in reader.pages:
        resume_text = resume_text + " " + page.extract_text()
    return resume_text

def to_chunks(text) -> list[str]:
    chunks = re.split(r"[\r\n•]+", text)
    result = []
    for chunk in chunks:
        chunk = chunk.strip(" -*\t")
        if len(chunk.split()) >= 4:
            result.append(chunk)
    return result

def tfidf_score(resume, job_desc) -> float:
    vectorizer = TfidfVectorizer(stop_words="english")
    features = vectorizer.fit_transform([resume, job_desc])
    score = cosine_similarity(features[0], features[1])
    return float(score[0][0])

def match(resume_chunks, job_desc_chunks) -> tuple[float, list[float], list[int]]:
    job_desc_emb = model.encode(job_desc_chunks, normalize_embeddings=True)
    resume_emb = model.encode(resume_chunks, normalize_embeddings=True)
    similarities = util.cos_sim(job_desc_emb, resume_emb)
    best_matches, idx = similarities.max(dim=1)
    score = best_matches.mean().item() * 100
    return score, best_matches.tolist(), idx.tolist()

def gaps(job_desc_chunks, resume_chunks, best_matches, idx, threshold=0.45):
    rows = []
    for i, req in enumerate(job_desc_chunks):
        if best_matches[i] < threshold:
            rows.append({"requirement": req, "score": round(best_matches[i], 2), "closest_bullet": resume_chunks[idx[i]]})
    return rows

def score_text(resume_text: str, job_desc: str) -> dict:
    resume_chunks = to_chunks(resume_text)
    job_desc_chunks = to_chunks(job_desc)
    if not resume_chunks or not job_desc_chunks:
        raise ValueError("Resume or job description has no usable text.")
    
    score, best_matches, idx = match(resume_chunks, job_desc_chunks)
    rows = gaps(job_desc_chunks, resume_chunks, best_matches, idx)
    return {"score": round(score, 1), "gaps": rows}

def rank_jobs(resume_text: str, job_descs: list[str]) -> list[dict]:
    resume_chunks = to_chunks(resume_text)
    resume_emb = model.encode(resume_chunks, normalize_embeddings=True)

    job_desc_chunks = []
    bounds = []                    
    for jd in job_descs:
        chunks = to_chunks(jd)
        start = len(job_desc_chunks)  
        job_desc_chunks.extend(chunks)
        bounds.append((start, len(job_desc_chunks)))
    job_desc_embs = model.encode(job_desc_chunks, normalize_embeddings=True)
    similarities = util.cos_sim(job_desc_embs, resume_emb)
    best_matches, idx = similarities.max(dim=1)
    best_matches, idx = best_matches.tolist(), idx.tolist()

    results = []
    for job_index, (start, end) in enumerate(bounds):
        if start == end:
            continue
        job_chunks = job_desc_chunks[start:end]
        job_best = best_matches[start:end]
        job_idx = idx[start:end]
        score = sum(job_best) / len(job_best) * 100
        rows = gaps(job_chunks, resume_chunks, job_best, job_idx)
        results.append({"job_index": job_index, "score": round(score, 1), "top_gaps": [r["requirement"] for r in rows[:3]]})

    results.sort(key=lambda r: r["score"], reverse=True)
    return results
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
        chunk = chunk.strip(" -&\t")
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


from pypdf import PdfReader
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def extract_text(pdf_path) -> str:
    reader = PdfReader(pdf_path)
    if len(reader.pages) > 2:
        print(f"Resume cannot be longer than 2 pages. This resume is ", {len(reader.pages)}, " pages.")
    resume_text = ""
    for page in reader.pages:
        resume_text = resume_text + " " + page.extract_text(0)
    return resume_text

def to_chunks(text) -> list[str]:
    chunks = re.split(r"[•-*\r?\n]", text)
    result = []
    for chunk in chunks:
        if len(chunk.split()) >= 4:
            result.append(chunk)
    return result

def tfidf_score(resume, job_desc) -> float:
    vectorizer = TfidfVectorizer(stop_words="english")
    features = vectorizer.fit_transform([resume, job_desc])
    score = cosine_similarity(features[0], features[1])
    return float(score[0][0])
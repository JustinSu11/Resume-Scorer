import spaces
import gradio as gr
import pandas as pd
import os
from matcher import extract_text, to_chunks, match, gaps

@spaces.GPU(duration=20)
def analyze(pdf_path: str, job_desc: str) -> tuple[float, pd.DataFrame]:
    if pdf_path is None:
        raise gr.Error("Please upload a resume PDF.")
    size_in_bytes = os.path.getsize(pdf_path)
    if size_in_bytes > (5 * 1024 * 1024):
        raise gr.Error("File is over 5 MB.")
    if len(job_desc.split()) < 30:
        raise gr.Error("Job description cannot be less than 30 words.")

    resume_text = extract_text(pdf_path)
    resume_chunks = to_chunks(resume_text)
    job_desc_chunks = to_chunks(job_desc)
    score, best_matches, idx = match(resume_chunks, job_desc_chunks)
    rows = gaps(job_desc_chunks, resume_chunks, best_matches, idx)

    gap_table = pd.DataFrame(rows, columns=["requirement", "score", "closest_bullet"])
    return round(score, 1), gap_table

demo = gr.Interface(fn=analyze, inputs=[gr.File(file_types=[".pdf"], label="Resume (PDF)"), gr.Textbox(lines=12, label="Job description")], outputs=[gr.Number(label="Match score"), gr.Dataframe(label="Missing requirements")], title="Resume Scorer", flagging_mode="never")

if __name__ == "__main__":
    demo.launch()
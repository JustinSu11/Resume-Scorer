import spaces
import gradio as gr
import pandas as pd
import os
import re
import matcher
from matcher import extract_text, score_text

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
    try:
        result = score_text(resume_text, job_desc)
    except ValueError as e:
        raise gr.Error(str(e))
    gap_table = pd.DataFrame(result["gaps"], columns=["requirement", "score", "closest_bullet"])
    return result["score"], gap_table

@spaces.GPU(duration=60)
def rank_jobs(resume_text: str, job_descs: str) -> list[dict]:
    """Rank job descriptions by how well a resume fits each one.

    Args:
        resume_text: Plain text of the candidate's resume.
        job_descs: Up to 25 job descriptions as plain text, separated by a
            line containing only ---

    Returns:
        One dict per job (job_index, score, top_gaps), best fit first.
        Scores are relative, so use them for ranking. Higher is better,
        and they typically fall between 20 and 50.
    """
    jd_list = [jd.strip() for jd in re.split(r"^\s*---\s*$", job_descs, flags=re.MULTILINE) if jd.strip()]
    if not jd_list:
        raise gr.Error("No job descriptions found.")
    if len(jd_list) > 25:
        raise gr.Error("Max 25 jobs per call.")
    try:
        return matcher.rank_jobs(resume_text, jd_list)
    except ValueError as e:
        raise gr.Error(str(e))

main_ui = gr.Interface(fn=analyze, inputs=[gr.File(file_types=[".pdf"], label="Resume (PDF)"), gr.Textbox(lines=12, label="Job description")], outputs=[gr.Number(label="Match score"), gr.Dataframe(label="Missing requirements")], title="Resume Scorer", flagging_mode="never")

rank_ui = gr.Interface(fn=rank_jobs, inputs=[gr.Textbox(lines=8, label="Resume text"), gr.Textbox(lines=12, label="Job descriptions (separate each with a line of ---)")], outputs=gr.JSON(label="Ranked jobs"), flagging_mode="never")

demo = gr.TabbedInterface([main_ui, rank_ui], ["Check one job", "Rank jobs (API)"])

if __name__ == "__main__":
    demo.launch(mcp_server=True)
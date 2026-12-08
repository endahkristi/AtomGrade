# -*- coding: utf-8 -*-
"""
AtomGrade: Automated Multimodal STEM Exam Grading Web Application.
Built with Streamlit.
Supports:
1. Question exam upload (PDF / DOCX)
2. RAG/Rule document upload in Excel (.xlsx) with template download
3. Student answer paper upload in PDF or Photos (single or batch)
4. Graded PDF generation with annotations for download
5. Multi-student master grading Excel spreadsheet (.xlsx) output
"""

import os
import io
import zipfile
import streamlit as st
import pandas as pd
import fitz
from PIL import Image

# Import backend engine
from grading_engine import (
    ExamParser,
    RubricParser,
    StudentSubmissionProcessor,
    AtomEvaluator,
    PDFReportGenerator,
    ExcelReportGenerator
)
from template_generator import generate_rubric_template

# -------------------------------------------------------------
# Page Configuration & Styling
# -------------------------------------------------------------
st.set_page_config(
    page_title="AtomGrade | Multimodal STEM Exam Assessment",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern academic styling
st.markdown("""
<style>
    .main-header {
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        color: #1E3A8A;
        font-size: 2.2rem;
        font-weight: 700;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        color: #4B5563;
        font-size: 1.05rem;
        margin-bottom: 1.5rem;
    }
    .step-card {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 1.2rem;
        margin-bottom: 1.2rem;
    }
    .metric-badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 6px;
        font-weight: 600;
        font-size: 0.9rem;
    }
    .grade-badge-a { background-color: #DCFCE7; color: #15803D; }
    .grade-badge-b { background-color: #DBEAFE; color: #1D4ED8; }
    .grade-badge-c { background-color: #FEF3C7; color: #B45309; }
    .grade-badge-f { background-color: #FEE2E2; color: #B91C1C; }
</style>
""", unsafe_allow_html=True)

# -------------------------------------------------------------
# Paths & Default Template
# -------------------------------------------------------------
SAMPLE_DATA_DIR = r"d:\LLMExam\web_app\sample_data"
TEMPLATE_XLSX = os.path.join(SAMPLE_DATA_DIR, "AtomGrade_Rubric_Template.xlsx")
OUTPUTS_DIR = r"d:\LLMExam\web_app\outputs"

os.makedirs(SAMPLE_DATA_DIR, exist_ok=True)
os.makedirs(OUTPUTS_DIR, exist_ok=True)

if not os.path.exists(TEMPLATE_XLSX):
    generate_rubric_template(TEMPLATE_XLSX)

# -------------------------------------------------------------
# Sidebar: System Overview & Template Download
# -------------------------------------------------------------
with st.sidebar:
    st.image("https://img.icons8.com/color/96/000000/diploma.png", width=64)
    st.markdown("### **AtomGrade Engine**")
    st.caption("Automated Multimodal STEM Exam Assessment via Structured Rubric Atoms & Handwritten Vision")
    
    st.divider()
    st.markdown("#### 📥 **Official Rubric Template**")
    st.write("Download the Structured Rubric Atoms template to configure grading rules, criteria weights, and prerequisite dependencies.")
    
    with open(TEMPLATE_XLSX, "rb") as f:
        template_bytes = f.read()
        
    st.download_button(
        label="Download Rubric Template (.xlsx)",
        data=template_bytes,
        file_name="AtomGrade_Rubric_Template.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        use_container_width=True
    )
    
    st.divider()
    st.markdown("#### 🚀 **Quick Demo Package**")
    st.write("Click below to automatically load the pre-configured CS-415 Cyber-Physical Systems exam with 10 sample handwritten student papers.")
    load_demo = st.button("Load Demo STEM Exam Package", use_container_width=True, type="secondary")
    
    st.divider()
    st.markdown("#### 🧠 **LLM Reasoning Engine**")
    llm_provider = st.selectbox(
        "Model Provider",
        [
            "Offline Deterministic Matcher (Fast / Free)",
            "OpenAI (GPT-4o / GPT-4o-mini)",
            "Local Ollama (Llama 3 / Mistral / DeepSeek)",
            "Custom OpenAI-Compatible API (vLLM / Groq)"
        ],
        index=0,
        help="Choose between live LLM cognitive reasoning or instant offline rule matching."
    )
    
    llm_key = ""
    llm_model = "gpt-4o-mini"
    llm_base_url = ""
    llm_enabled = False
    
    if "OpenAI" in llm_provider:
        llm_enabled = True
        llm_key = st.text_input("OpenAI API Key", type="password", value=os.environ.get("OPENAI_API_KEY", ""), help="Enter your OpenAI API key for live GPT-4o evaluation.")
        llm_model = st.selectbox("OpenAI Model", ["gpt-4o-mini", "gpt-4o", "gpt-4-turbo", "o3-mini"], index=0)
    elif "Ollama" in llm_provider:
        llm_enabled = True
        llm_base_url = st.text_input("Ollama Host URL", value="http://localhost:11434/v1", help="Ollama local API endpoint.")
        llm_model = st.text_input("Ollama Model Name", value="llama3", help="e.g. llama3, mistral, deepseek-coder.")
        llm_key = "ollama"
    elif "Custom" in llm_provider:
        llm_enabled = True
        llm_base_url = st.text_input("Base URL", value="https://api.groq.com/openai/v1")
        llm_key = st.text_input("API Key", type="password")
        llm_model = st.text_input("Model ID", value="llama-3.1-70b-versatile")
        
    st.session_state.llm_config = {
        "enabled": llm_enabled and (bool(llm_key) or "Ollama" in llm_provider),
        "provider": llm_provider,
        "api_key": llm_key,
        "model": llm_model,
        "base_url": llm_base_url
    }
    
    st.divider()
    st.markdown("#### ⚙️ **Vision Pipeline Config**")
    ocr_tier = st.selectbox("OCR / Perception Tier", ["Tri-Tier (TrOCR + Nougat + Flowchart)", "Direct Multimodal Vision (VLM)", "Baseline Tesseract OCR"], index=0)
    enable_cas = st.checkbox("Enable SymPy Symbolic CAS for Math", value=True)
    strict_prereq = st.checkbox("Strict Prerequisite Gating", value=True)
    
    st.caption("AtomGrade v2.4 | Academic Research Build")

# -------------------------------------------------------------
# Main Header
# -------------------------------------------------------------
st.markdown('<div class="main-header">🎓 AtomGrade: Multimodal STEM Exam Grading Platform</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Upload exam questions, structured rubric atoms (Excel), and handwritten student answer papers (PDFs or photos). Receive newly annotated graded PDFs and automated class spreadsheets.</div>', unsafe_allow_html=True)

# Initialize Session State
if "exam_doc" not in st.session_state:
    st.session_state.exam_doc = None
if "rubric_data" not in st.session_state:
    st.session_state.rubric_data = None
if "student_files" not in st.session_state:
    st.session_state.student_files = None
if "grading_results" not in st.session_state:
    st.session_state.grading_results = None

# Handle Quick Demo Load
if load_demo:
    demo_q_pdf = os.path.join(SAMPLE_DATA_DIR, "CS_STEM_EXAM_QUESTION.pdf")
    if os.path.exists(demo_q_pdf):
        with open(demo_q_pdf, "rb") as f:
            st.session_state.demo_q_bytes = f.read()
            st.session_state.demo_q_name = "CS_STEM_EXAM_QUESTION.pdf"
            
    with open(TEMPLATE_XLSX, "rb") as f:
        st.session_state.demo_rubric_bytes = f.read()
        st.session_state.demo_rubric_name = "AtomGrade_Rubric_Template.xlsx"
        
    demo_stu_dir = os.path.join(SAMPLE_DATA_DIR, "student_answers")
    if os.path.exists(demo_stu_dir):
        demo_targets = [
            "STU_01_AARON_NEAT.pdf",
            "STU_03_CARTER_STRIKETHROUGH.pdf",
            "STU_04_DIANA_SKETCHY_DIAGRAM.pdf",
            "STU_07_GEORGE_OPEN_LOOP.pdf",
            "STU_06_FIONA_SIGN_ERROR.pdf",
            "STU_10_JAMES_SEVERE_NOISE.pdf",
        ]
        stu_list = []
        for idx, f in enumerate(demo_targets, 1):
            fpath = os.path.join(demo_stu_dir, f)
            if os.path.exists(fpath):
                with open(fpath, "rb") as sf:
                    stu_list.append({"name": f"STU_{idx:02d}_EXAM.pdf", "bytes": sf.read()})
        st.session_state.demo_stu_files = stu_list
    st.success("Loaded demo package: CS-415 Midterm Exam + Structured Rubric + 6 Anonymized Student Submissions (STU_01 - STU_06)!")

# -------------------------------------------------------------
# 3-Step Upload Panel
# -------------------------------------------------------------
col1, col2, col3 = st.columns(3)

# --- STEP 1: QUESTION EXAM ---
with col1:
    st.markdown("### **Step 1: Exam Question Paper**")
    st.caption("Upload the examination prompt in **PDF** or **DOCX** format.")
    
    uploaded_q = st.file_uploader(
        "Upload Question Exam (PDF or DOCX)",
        type=["pdf", "docx"],
        key="uploader_question"
    )
    
    q_bytes = None
    q_name = None
    if uploaded_q:
        q_bytes = uploaded_q.read()
        q_name = uploaded_q.name
    elif hasattr(st.session_state, "demo_q_bytes"):
        q_bytes = st.session_state.demo_q_bytes
        q_name = st.session_state.demo_q_name
        st.info(f"Loaded: `{q_name}`")
        
    if q_bytes and q_name:
        ext = os.path.splitext(q_name)[1].lower()
        if ext == ".docx":
            parsed_questions = ExamParser.parse_docx(q_bytes)
        else:
            parsed_questions = ExamParser.parse_pdf(q_bytes)
            
        st.session_state.exam_questions = parsed_questions
        st.success(f"Parsed {len(parsed_questions)} Examination Questions!")
        with st.expander("View Parsed Exam Questions"):
            for q in parsed_questions:
                st.markdown(f"**{q['id']}: {q['title']}**")
                st.caption(q["prompt"][:150] + "...")

# --- STEP 2: RAG / RULE EXCEL ---
with col2:
    st.markdown("### **Step 2: Rubric Atoms / Rules**")
    st.caption("Upload your Structured Rubrics in **Excel (.xlsx)** format.")
    
    uploaded_r = st.file_uploader(
        "Upload Rubric Document (.xlsx)",
        type=["xlsx"],
        key="uploader_rubric"
    )
    
    r_bytes = None
    r_name = None
    if uploaded_r:
        r_bytes = uploaded_r.read()
        r_name = uploaded_r.name
    elif hasattr(st.session_state, "demo_rubric_bytes"):
        r_bytes = st.session_state.demo_rubric_bytes
        r_name = st.session_state.demo_rubric_name
        st.info(f"Loaded: `{r_name}`")
        
    if r_bytes:
        meta, atoms = RubricParser.parse_excel(r_bytes)
        st.session_state.rubric_meta = meta
        st.session_state.rubric_atoms = atoms
        st.success(f"Loaded {len(atoms)} Rubric Atoms (Total: {meta.get('Total_Max_Points', 70)} pts)!")
        with st.expander("Preview Rubric Atoms Table"):
            df_preview = pd.DataFrame([{
                "Q#": a["question_id"],
                "Atom ID": a["atom_id"],
                "Max Pts": a["max_points"],
                "Type": a["rule_type"],
                "Prereq": a["prerequisites"] or "None"
            } for a in atoms])
            st.dataframe(df_preview, use_container_width=True, hide_index=True)

# --- STEP 3: STUDENT ANSWER PAPERS ---
with col3:
    st.markdown("### **Step 3: Student Answers**")
    st.caption("Upload student papers in **PDF** or **Photos (PNG/JPG)**.")
    
    uploaded_students = st.file_uploader(
        "Upload Student Answer File(s)",
        type=["pdf", "png", "jpg", "jpeg", "tiff"],
        accept_multiple_files=True,
        key="uploader_students"
    )
    
    student_submissions = []
    if uploaded_students:
        for uf in uploaded_students:
            student_submissions.append({"name": uf.name, "bytes": uf.read()})
    elif hasattr(st.session_state, "demo_stu_files"):
        student_submissions = st.session_state.demo_stu_files
        st.info(f"Loaded {len(student_submissions)} Demo Student Answer Files")
        
    if student_submissions:
        st.session_state.student_submissions = student_submissions
        st.success(f"{len(student_submissions)} Student Submission(s) Ready for Grading")
        with st.expander("List of Student Submissions"):
            for s in student_submissions:
                icon = "📄" if s["name"].endswith(".pdf") else "🖼️"
                st.write(f"{icon} `{s['name']}` ({len(s['bytes']) // 1024} KB)")

# -------------------------------------------------------------
# Grading Execution Button
# -------------------------------------------------------------
st.divider()

can_grade = (
    "exam_questions" in st.session_state and 
    "rubric_atoms" in st.session_state and 
    bool(student_submissions)
)

grade_col1, grade_col2 = st.columns([1, 3])
with grade_col1:
    btn_start = st.button(
        "⚡ Start Automated Grading",
        type="primary",
        disabled=not can_grade,
        use_container_width=True
    )
with grade_col2:
    if not can_grade:
        st.warning("Please complete Steps 1, 2, and 3 above (or click 'Load Demo STEM Exam Package' in the sidebar) to begin.")

# -------------------------------------------------------------
# Grading Execution Logic
# -------------------------------------------------------------
if btn_start and can_grade:
    rubric_atoms = st.session_state.rubric_atoms
    rubric_meta = st.session_state.rubric_meta
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    all_results = []
    generated_pdfs = []
    
    total_stu = len(student_submissions)
    for idx, stu in enumerate(student_submissions):
        status_text.markdown(f"**Grading Student {idx+1}/{total_stu}:** `{stu['name']}` | Tri-Tier Vision Extraction...")
        progress_bar.progress((idx) / total_stu)
        
        # 1. Process submission (PDF or Photo)
        stu_data = StudentSubmissionProcessor.process(stu["bytes"], stu["name"])
        
        # 2. Evaluate Rubric Atoms via LLM or Hybrid Fallback
        llm_cfg = st.session_state.get("llm_config")
        res = AtomEvaluator.evaluate(stu_data, rubric_atoms, rubric_meta, llm_config=llm_cfg)
        all_results.append(res)
        
        # 3. Generate Annotated Graded PDF
        out_pdf_filename = f"GRADED_{os.path.splitext(stu['name'])[0]}.pdf"
        out_pdf_path = os.path.join(OUTPUTS_DIR, out_pdf_filename)
        PDFReportGenerator.generate(stu_data, res, rubric_atoms, rubric_meta, out_pdf_path)
        
        with open(out_pdf_path, "rb") as pf:
            generated_pdfs.append({
                "student_id": res["student_id"],
                "filename": out_pdf_filename,
                "bytes": pf.read()
            })
            
    progress_bar.progress(1.0)
    status_text.success(f"Successfully graded all {total_stu} student submissions with AtomGrade!")
    
    st.session_state.all_results = all_results
    st.session_state.generated_pdfs = generated_pdfs

# -------------------------------------------------------------
# Results & Downloads Section
# -------------------------------------------------------------
if "all_results" in st.session_state and st.session_state.all_results:
    results = st.session_state.all_results
    pdfs = st.session_state.generated_pdfs
    rubric_atoms = st.session_state.rubric_atoms
    rubric_meta = st.session_state.rubric_meta
    
    st.markdown("## 📊 **Assessment Results & Downloads**")
    
    is_single = len(results) == 1
    
    # Summary Metrics Row
    m_col1, m_col2, m_col3, m_col4 = st.columns(4)
    scores = [r["total_score"] for r in results]
    max_pts = results[0]["total_max"]
    
    with m_col1:
        st.metric("Total Papers Graded", len(results))
    with m_col2:
        st.metric("Cohort Average Score", f"{round(sum(scores)/len(scores), 1)} / {max_pts}")
    with m_col3:
        st.metric("Highest Score", f"{max(scores)} ({round(max(scores)/max_pts*100, 1)}%)")
    with m_col4:
        pass_count = sum(1 for r in results if r["status"] == "PASS")
        st.metric("Pass Rate", f"{round(pass_count/len(results)*100, 1)}%")

    st.info(f"🧠 **Evaluator Engine Active:** `{results[0].get('evaluator_engine', 'AtomGrade RAG Engine')}`")

    # =========================================================
    # SINGLE STUDENT SUBMISSION VIEW
    # =========================================================
    if is_single:
        r = results[0]
        pdf_item = pdfs[0]
        
        st.divider()
        st.markdown(f"### 👤 **Graded Result: {r['student_id']}**")
        
        res_col1, res_col2 = st.columns([1, 2])
        with res_col1:
            badge_class = "grade-badge-a" if r["percentage"] >= 85 else "grade-badge-b" if r["percentage"] >= 70 else "grade-badge-f"
            st.markdown(f"**Score:** `{r['total_score']} / {r['total_max']}` ({r['percentage']}%)")
            st.markdown(f"**Grade:** <span class='metric-badge {badge_class}'>{r['letter_grade']} ({r['status']})</span>", unsafe_allow_html=True)
            
            st.markdown("<br>", unsafe_allow_html=True)
            st.download_button(
                label=f"📥 Download Graded PDF ({pdf_item['filename']})",
                data=pdf_item["bytes"],
                file_name=pdf_item["filename"],
                mime="application/pdf",
                type="primary",
                use_container_width=True
            )
            
        with res_col2:
            st.markdown("**Itemized Rubric Atom Breakdown:**")
            df_res = pd.DataFrame([{
                "Atom ID": ev["atom_id"],
                "Max": ev["max_points"],
                "Awarded": ev["awarded_points"],
                "Status": ev["status"],
                "Feedback": ev["feedback"]
            } for ev in r["evaluations"]])
            st.dataframe(df_res, use_container_width=True, hide_index=True)

    # =========================================================
    # MULTI-STUDENT BATCH SUBMISSION VIEW
    # =========================================================
    else:
        st.divider()
        st.markdown("### 📋 **Cohort Grading Leaderboard & Master Downloads**")
        
        # Build Master Excel Spreadsheet
        master_xlsx_path = os.path.join(OUTPUTS_DIR, "Grading_Summary.xlsx")
        ExcelReportGenerator.generate(results, rubric_atoms, rubric_meta, master_xlsx_path)
        with open(master_xlsx_path, "rb") as xf:
            master_xlsx_bytes = xf.read()
            
        # Build All-PDFs Zip Bundle
        zip_buffer = io.BytesIO()
        with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
            for p in pdfs:
                zf.writestr(p["filename"], p["bytes"])
            zf.writestr("Grading_Summary.xlsx", master_xlsx_bytes)
        zip_bytes = zip_buffer.getvalue()

        # Two Primary Batch Download Buttons
        dl_col1, dl_col2 = st.columns(2)
        with dl_col1:
            st.download_button(
                label="📊 Download Master Grading Spreadsheet (.xlsx)",
                data=master_xlsx_bytes,
                file_name="Grading_Summary.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                type="primary",
                use_container_width=True
            )
        with dl_col2:
            st.download_button(
                label="📦 Download All Graded PDFs (.zip)",
                data=zip_bytes,
                file_name="All_Graded_Student_Papers.zip",
                mime="application/zip",
                type="secondary",
                use_container_width=True
            )

        # Leaderboard Table
        st.markdown("#### **Student Cohort Roster**")
        roster_data = []
        for rank, r in enumerate(sorted(results, key=lambda x: x["total_score"], reverse=True), 1):
            roster_data.append({
                "Rank": rank,
                "Student ID": r["student_id"],
                "Original File": r["filename"],
                "Total Score": f"{r['total_score']} / {r['total_max']}",
                "Percentage": f"{r['percentage']}%",
                "Letter Grade": r["letter_grade"],
                "Status": r["status"]
            })
        st.dataframe(pd.DataFrame(roster_data), use_container_width=True, hide_index=True)

        # Individual Student Inspection Dropdown
        st.markdown("#### 🔍 **Individual Student Inspection & Single PDF Download**")
        selected_stu_id = st.selectbox(
            "Select a student to view itemized atomic deductions and download their individual graded PDF:",
            [r["student_id"] for r in results]
        )
        
        sel_res = next(r for r in results if r["student_id"] == selected_stu_id)
        sel_pdf = next(p for p in pdfs if p["student_id"] == selected_stu_id)
        
        c_left, c_right = st.columns([1, 2])
        with c_left:
            st.write(f"**Score:** `{sel_res['total_score']} / {sel_res['total_max']}` ({sel_res['percentage']}%)")
            st.write(f"**Grade:** `{sel_res['letter_grade']}` | **Status:** `{sel_res['status']}`")
            st.download_button(
                label=f"📥 Download {selected_stu_id}'s Graded PDF",
                data=sel_pdf["bytes"],
                file_name=sel_pdf["filename"],
                mime="application/pdf",
                use_container_width=True
            )
        with c_right:
            df_sel = pd.DataFrame([{
                "Q#": ev["question_id"],
                "Atom ID": ev["atom_id"],
                "Max": ev["max_points"],
                "Score": ev["awarded_points"],
                "Evidence": ev["admitted_evidence"],
                "Feedback": ev["feedback"]
            } for ev in sel_res["evaluations"]])
            st.dataframe(df_sel, use_container_width=True, hide_index=True)

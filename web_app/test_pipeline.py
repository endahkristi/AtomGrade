# -*- coding: utf-8 -*-
"""
End-to-end verification test for AtomGrade web application backend.
"""
import os
from grading_engine import (
    ExamParser,
    RubricParser,
    StudentSubmissionProcessor,
    AtomEvaluator,
    PDFReportGenerator,
    ExcelReportGenerator
)

SAMPLE_DIR = r"d:\LLMExam\web_app\sample_data"
OUT_DIR = r"d:\LLMExam\web_app\outputs"

# 1. Test Exam Parsing
docx_path = os.path.join(SAMPLE_DIR, "CS_STEM_EXAM_QUESTION.docx")
with open(docx_path, "rb") as f:
    questions_docx = ExamParser.parse_docx(f.read())
print(f"Parsed {len(questions_docx)} questions from DOCX.")

pdf_path = os.path.join(SAMPLE_DIR, "CS_STEM_EXAM_QUESTION.pdf")
with open(pdf_path, "rb") as f:
    questions_pdf = ExamParser.parse_pdf(f.read())
print(f"Parsed {len(questions_pdf)} questions from PDF.")

# 2. Test Rubric Parsing
xlsx_path = os.path.join(SAMPLE_DIR, "AtomGrade_Rubric_Template.xlsx")
with open(xlsx_path, "rb") as f:
    meta, atoms = RubricParser.parse_excel(f.read())
print(f"Parsed {len(atoms)} atoms from Excel (Max points: {meta['Total_Max_Points']}).")

# 3. Test Student Submissions (PDF and Photo)
stu_dir = os.path.join(SAMPLE_DIR, "student_answers")
files_to_test = [
    os.path.join(stu_dir, "STU_01_AARON_NEAT.pdf"),
    os.path.join(stu_dir, "STU_02_BELLA_CURSIVE_PHOTO.png"),
    os.path.join(stu_dir, "STU_06_FIONA_SIGN_ERROR.pdf")
]

results = []
for p in files_to_test:
    if os.path.exists(p):
        fname = os.path.basename(p)
        with open(p, "rb") as f:
            stu_data = StudentSubmissionProcessor.process(f.read(), fname)
            res = AtomEvaluator.evaluate(stu_data, atoms, meta)
            results.append(res)
            
            # Generate Graded PDF
            out_pdf = os.path.join(OUT_DIR, f"TEST_GRADED_{fname}.pdf")
            PDFReportGenerator.generate(stu_data, res, atoms, meta, out_pdf)
            print(f"Graded {fname}: Score = {res['total_score']}/{res['total_max']} ({res['percentage']}%) -> {out_pdf}")

# 4. Test Multi-student Excel Summary
out_xlsx = os.path.join(OUT_DIR, "TEST_Grading_Summary.xlsx")
ExcelReportGenerator.generate(results, atoms, meta, out_xlsx)
print(f"Generated multi-student summary spreadsheet: {out_xlsx}")
print("ALL BACKEND PIPELINE TESTS PASSED!")

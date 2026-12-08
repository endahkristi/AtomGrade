# AtomGrade-IoT
Edge-cloud collaborative AI framework for multimodal handwritten STEM exam grading using structured rubric atoms and symbolic verification.
## Contents
- `Supplementary_Experimental_Evidence.pdf`: Audit dossier with full per-submission (`STU_01`-`STU_10`) tables, 16-atom rubric contract, rate-limit anomaly log, emulated CPU OCR profiling, and Section 9 visual dataset & OCR capability/limitation showcase.
- `figures/`: `dataset_ocr_limitations.png` (2x2 annotated showcase of real handwritten OCR capabilities & limitations).
- `logs/`: Raw measured JSON telemetry (`cloud_large_measured.json`, `measured_vision_gpt4o_handwritten.json`, `measured_ocr_gpt4o_handwritten.json`, `handwritten_ocr_transcripts.json`, `measured_groq_openai_gpt-oss-120b.json`, `measured_groq_openai_gpt-oss-20b.json`, `measured_ollama_qwen2.5_7b.json`, `measured_ollama_qwen2.5_7b_ocr_hw.json`, `measured_ollama_qwen2.5_1.5b.json`, `measured_ollama_qwen2.5_1.5b_ocr_hw.json`, `ablation_measured.json`, `ablation_handwritten_measured.json`) plus emulated workstation OCR sweep (`experiment_results.json`).
- `scripts/`: Live/ablation execution (`measure_cloud_large.py` and `measure_ablation.py`).
- `data/`: `AtomGrade_Rubric_Template.xlsx`, `CS_STEM_EXAM_QUESTION.pdf`.
- `web_app/`: Interactive Streamlit grading prototype (`app.py`, `grading_engine.py`, `template_generator.py`, `test_pipeline.py`).

## Quick Check
```bash
python scripts/measure_cloud_large.py
python scripts/measure_ablation.py

"""
Live Empirical Measurement Script for Table II / Table III Cloud & OpenAI-Compatible Endpoints.
Evaluates the 10-submission STEM-7-Exam Benchmark against Structured Rubric Atoms
using OpenAI or any OpenAI-compatible API (--base-url, e.g. Groq or local Ollama) at T=0.0:
  - QWK (kappa), Pearson (r), MAE (10-point scale)
  - Wall-clock API Latency (s)
  - Actual Token Usage & Cost / 100 Submissions ($)

Usage (PowerShell):
  # 1) OpenAI (default)
  $env:OPENAI_API_KEY="sk-..."
  python d:/LLMExam/laptop_experiments/measure_cloud_large.py

  # 2) Groq Developer Free Tier
  $env:GROQ_API_KEY="gsk_..."
  python d:/LLMExam/laptop_experiments/measure_cloud_large.py `
    --base-url https://api.groq.com/openai/v1 `
    --model llama-3.3-70b-versatile

  # 3) Local Ollama
  python d:/LLMExam/laptop_experiments/measure_cloud_large.py `
    --base-url http://localhost:11434/v1 `
    --model qwen2.5:7b

"""

import os
import sys
import re
import ast
import json
import time
import base64
import argparse
import numpy as np
import openpyxl


def load_dotenv_quietly():
    """Loads environment variables from ~/.env or project .env without printing secrets."""
    for env_path in [os.path.join(os.path.expanduser("~"), ".env"), os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".env")]:
        try:
            if os.path.exists(env_path):
                with open(env_path, "r", encoding="utf-8", errors="ignore") as f:
                    for line in f:
                        s = line.strip()
                        if not s or s.startswith("#") or "=" not in s:
                            continue
                        k, v = s.split("=", 1)
                        k = k.strip()
                        v = v.strip().strip('"').strip("'")
                        if k and v:
                            os.environ[k] = v
        except OSError:
            pass


load_dotenv_quietly()

if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))


def load_student_profiles():
    """Loads STUDENT_PROFILES safely via AST without importing PyMuPDF/fitz."""
    src_path = os.path.join(PROJECT_DIR, "ocr_benchmarking_experiment", "generate_10_handwritten_student_exams.py")
    with open(src_path, "r", encoding="utf-8") as f:
        tree = ast.parse(f.read(), filename=src_path)
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "STUDENT_PROFILES":
                    return ast.literal_eval(node.value)
    raise RuntimeError("STUDENT_PROFILES not found in generate_10_handwritten_student_exams.py")


STUDENT_PROFILES = load_student_profiles()


# ============================================================================
# METRICS (Matches Table II 0-10 Scale & comparison_rag_benchmark/metrics.py)
# ============================================================================
def compute_qwk(predictions, ground_truth, min_rating=0, max_rating=10):
    p = np.round(np.array(predictions)).astype(int)
    g = np.round(np.array(ground_truth)).astype(int)
    num_classes = int(max_rating - min_rating) + 1
    o = np.zeros((num_classes, num_classes))
    for pred, actual in zip(p, g):
        o[min(num_classes - 1, max(0, pred)), min(num_classes - 1, max(0, actual))] += 1
    w = np.zeros((num_classes, num_classes))
    for i in range(num_classes):
        for j in range(num_classes):
            w[i, j] = ((i - j) ** 2) / ((num_classes - 1) ** 2)
    hist_p = np.sum(o, axis=1)
    hist_g = np.sum(o, axis=0)
    denom_sum = np.sum(o)
    e = np.outer(hist_p, hist_g) / max(denom_sum, 1.0)
    numerator = np.sum(w * o)
    denominator = np.sum(w * e)
    if denominator == 0:
        return 1.0
    return round(float(1.0 - (numerator / denominator)), 3)


def compute_pearson_r(x, y):
    arr_x, arr_y = np.array(x), np.array(y)
    if np.std(arr_x) == 0 or np.std(arr_y) == 0:
        return 0.0
    return round(float(np.corrcoef(arr_x, arr_y)[0, 1]), 3)


def compute_mae(predictions, ground_truth):
    return round(float(np.mean(np.abs(np.array(predictions) - np.array(ground_truth)))), 2)


# ============================================================================
# RUBRIC & SUBMISSION LOADERS
# ============================================================================
def load_rubric_atoms(xlsx_path):
    wb = openpyxl.load_workbook(xlsx_path, data_only=True)
    ws = wb["Rubric_Atoms"]
    atoms = []
    for row in ws.iter_rows(min_row=2, values_only=True):
        if not row or not row[0]:
            continue
        atoms.append({
            "question_id": str(row[0]).strip(),
            "question_title": str(row[1] or "").strip(),
            "atom_id": str(row[2]).strip(),
            "description": str(row[3] or "").strip(),
            "max_points": float(row[4] or 0.0),
            "rule_type": str(row[5] or "BINARY").strip().upper(),
            "prerequisites": str(row[6]).strip() if row[6] and str(row[6]).strip().lower() != "none" else None,
            "canonical_answer": str(row[7] or "").strip(),
            "acceptable_alternatives": str(row[8] or "").strip(),
            "deduction_condition": str(row[9] or "").strip(),
        })
    return atoms


def build_prompt(rubric_atoms, submission_text):
    system_prompt = (
        "You are AtomGrade, a strict university STEM examiner evaluating student submissions "
        "against Structured Rubric Atoms.\n"
        "RULES:\n"
        "1. Verify each atom strictly against demonstrable student evidence.\n"
        "2. Enforce Prerequisite Gating: if a prerequisite atom failed (0 pts), downstream dependent atoms receive 0.\n"
        "3. Apply exact deduction conditions (e.g., sign inversion -50%, missing derivative -4.0, open-loop cap).\n"
        "4. Return STRICT JSON: {\"evaluations\": [{\"atom_id\": str, \"awarded_points\": float, \"reason\": str}]}"
    )
    user_payload = json.dumps({
        "rubric_atoms": rubric_atoms,
        "student_submission_text": submission_text,
    }, indent=2)
    return system_prompt, user_payload


def apply_prerequisite_gating(eval_list, rubric_atoms):
    score_map = {}
    max_map = {a["atom_id"]: a["max_points"] for a in rubric_atoms}
    prereq_map = {a["atom_id"]: a["prerequisites"] for a in rubric_atoms}

    for item in eval_list:
        aid = item.get("atom_id")
        if aid in max_map:
            pts = float(item.get("awarded_points", 0.0))
            score_map[aid] = min(max(pts, 0.0), max_map[aid])

    total = 0.0
    for a in rubric_atoms:
        aid = a["atom_id"]
        pts = score_map.get(aid, 0.0)
        pre = prereq_map.get(aid)
        if pre and score_map.get(pre, 0.0) <= 0.0:
            pts = 0.0
            score_map[aid] = 0.0
        total += pts
    return round(total, 2)


def extract_json_object(raw_text):
    """Extracts a JSON object cleanly even with <think> tags or markdown fences."""
    text = (raw_text or "").strip()
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if match:
            return json.loads(match.group(0))
        raise


def is_local_endpoint(base_url):
    if not base_url:
        return False
    lowered = base_url.lower()
    return ("localhost" in lowered) or ("127.0.0.1" in lowered) or ("0.0.0.0" in lowered)


def photo_path_for(student_id):
    return os.path.join(PROJECT_DIR, "web_app", "sample_data", "student_answers", f"{student_id}_PHOTO.png")


def encode_image_b64(img_path):
    with open(img_path, "rb") as f:
        return base64.b64encode(f.read()).decode("ascii")


def normalized_cer(hyp, ref):
    """Computes character error rate (%) using Levenshtein edit distance."""
    a, b = re.sub(r"\s+", " ", (hyp or "").strip()), re.sub(r"\s+", " ", (ref or "").strip())
    if not b:
        return 0.0
    dp = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev = dp[0]
        dp[0] = i
        for j, cb in enumerate(b, 1):
            cur = dp[j]
            dp[j] = prev if ca == cb else 1 + min(prev, dp[j], dp[j - 1])
            prev = cur
    return round(100.0 * dp[-1] / len(b), 2)


def default_output_path(model_name, base_url, vision_images=False, transcripts_json=None):
    if not base_url and model_name == "gpt-4o-2024-08-06":
        if vision_images:
            return os.path.join(SCRIPT_DIR, "measured_vision_gpt4o_handwritten.json")
        if transcripts_json:
            return os.path.join(SCRIPT_DIR, "measured_ocr_gpt4o_handwritten.json")
        return os.path.join(SCRIPT_DIR, "cloud_large_measured.json")
    provider = "openai"
    if base_url:
        if "groq" in base_url.lower():
            provider = "groq"
        elif is_local_endpoint(base_url):
            provider = "ollama"
        else:
            provider = "custom"
    safe_model = re.sub(r"[^A-Za-z0-9_.-]+", "_", model_name).strip("_")
    suffix = "_vision" if vision_images else ("_ocr_hw" if transcripts_json else "")
    return os.path.join(SCRIPT_DIR, f"measured_{provider}_{safe_model}{suffix}.json")


# ============================================================================
# MAIN BENCHMARK RUNNER
# ============================================================================
def main():
    parser = argparse.ArgumentParser(
        description="Measure Cloud or OpenAI-Compatible Endpoints (--base-url) on STEM-7-Exam Benchmark."
    )
    parser.add_argument("--model", default="gpt-4o-2024-08-06", help="Model ID (e.g. gpt-4o-2024-08-06, llama-3.3-70b-versatile, qwen2.5:7b)")
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", None), help="OpenAI-compatible base URL (e.g. https://api.groq.com/openai/v1 or http://localhost:11434/v1)")
    parser.add_argument("--api-key", default=None, help="Optional API key override (otherwise uses OPENAI_API_KEY, GROQ_API_KEY, or 'ollama' for localhost)")
    parser.add_argument("--input-price", type=float, default=None, help="USD per 1M input tokens (default: $2.50 OpenAI, $0.00 custom --base-url)")
    parser.add_argument("--output-price", type=float, default=None, help="USD per 1M output tokens (default: $10.00 OpenAI, $0.00 custom --base-url)")
    parser.add_argument("--ocr-overhead-s", type=float, default=0.0, help="Optional measured TrOCR-L/Nougat cloud OCR latency per exam (s)")
    parser.add_argument("--max-tokens", type=int, default=4096, help="Max completion tokens including reasoning tokens (default: 4096)")
    parser.add_argument("--reasoning-effort", default=None, help="Optional reasoning effort ('low', 'medium', 'high'; auto-sets 'low' for gpt-oss models)")
    parser.add_argument("--delay-s", type=float, default=0.0, help="Optional pause (seconds) between submissions to stay under free-tier TPM")
    parser.add_argument("--vision-images", action="store_true", help="Send actual *_PHOTO.png handwritten exam scans directly as high-detail vision images")
    parser.add_argument("--transcribe-images", default=None, help="Transcribe all 10 *_PHOTO.png handwritten scans via Vision API and save JSON to this path")
    parser.add_argument("--transcripts-json", default=None, help="Evaluate using previously transcribed handwritten OCR JSON (from --transcribe-images)")
    parser.add_argument("--out-json", default=None, help="Optional output JSON path (defaults to model/provider-specific file so cloud_large_measured.json is preserved)")
    parser.add_argument("--list-models", action="store_true", help="List active model IDs available at --base-url and exit")
    parser.add_argument("--dry-run", action="store_true", help="Verify pipeline and schema without making live API calls")
    args = parser.parse_args()

    base_url = args.base_url.strip() if args.base_url else None
    input_price = args.input_price if args.input_price is not None else (0.0 if base_url else 2.50)
    output_price = args.output_price if args.output_price is not None else (0.0 if base_url else 10.00)
    out_json = args.out_json or default_output_path(args.model, base_url, vision_images=args.vision_images, transcripts_json=args.transcripts_json)

    api_key = (args.api_key or "").strip()
    if not api_key:
        if base_url and "groq" in base_url.lower():
            api_key = os.environ.get("GROQ_API_KEY", "").strip() or os.environ.get("OPENAI_API_KEY", "").strip()
        else:
            api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key and is_local_endpoint(base_url):
        api_key = "ollama"

    if not args.dry_run and not api_key:
        env_hint = "GROQ_API_KEY" if (base_url and "groq" in base_url.lower()) else "OPENAI_API_KEY"
        print(f"ERROR: {env_hint} environment variable is not set (or pass --api-key).")
        print("Set it in PowerShell first, e.g.:")
        print(f'  $env:{env_hint}="your-api-key"')
        print(f"  python {os.path.abspath(__file__)} --model {args.model}" + (f" --base-url {base_url}" if base_url else ""))
        sys.exit(1)

    xlsx_path = os.path.join(PROJECT_DIR, "web_app", "sample_data", "AtomGrade_Rubric_Template.xlsx")
    rubric_atoms = load_rubric_atoms(xlsx_path)

    client = None
    if not args.dry_run:
        import openai
        client = openai.OpenAI(api_key=api_key, base_url=base_url, timeout=300.0, max_retries=0)

    endpoint_label = base_url or "https://api.openai.com/v1"

    def print_available_models():
        try:
            models = sorted(getattr(m, "id", str(m)) for m in client.models.list().data)
            print(f"Available models at {endpoint_label} ({len(models)} total):")
            for mid in models[:25]:
                print(f"  - {mid}")
            if len(models) > 25:
                print(f"  ... ({len(models) - 25} more)")
        except Exception as list_exc:
            print(f"(Could not fetch model list from {endpoint_label}: {list_exc})")

    if args.list_models:
        if args.dry_run:
            print(f"[DRY RUN] Would list models at {endpoint_label}")
        else:
            print_available_models()
        return

    if args.transcribe_images:
        print("=" * 88)
        print(f"HANDWRITTEN IMAGE OCR TRANSCRIPTION ({args.model} | photos=10 | dry_run={args.dry_run})")
        print("=" * 88)
        ocr_sys = (
            "You are a precise handwritten STEM exam OCR & HTR transcriber. "
            "Read the handwritten answers on the attached exam sheet image ONLY (do not invent missing text; "
            "ignore crossed-out red strikethrough text if corrected in green/margin, or mark [crossed out: ...] faithfully). "
            "For Question 3 flowchart, convert the boxes/diamonds/arrows (including any left-margin dashed loop back to S1) into Mermaid syntax like 'graph TD; S1[...] --> ...'. "
            "Return STRICT JSON with keys: q1_error, q1_pid, q1_gains, q2_code, q3_chart, q4_essay, q5_plot."
        )
        transcripts = []
        cers, tlats, tcosts = [], [], []
        tot_in, tot_out = 0, 0
        for idx, stu in enumerate(STUDENT_PROFILES, 1):
            sid = f"STU_{idx:02d}"
            img_path = photo_path_for(stu["id"])
            if not os.path.exists(img_path):
                raise FileNotFoundError(f"Missing handwritten image: {img_path}")
            t0 = time.perf_counter()
            if args.dry_run:
                fields = {k: stu[k] for k in ("q1_error", "q1_pid", "q1_gains", "q2_code", "q3_chart", "q4_essay", "q5_plot")}
                in_tok, out_tok = 1100, 320
            else:
                b64 = encode_image_b64(img_path)
                resp = client.chat.completions.create(
                    model=args.model,
                    temperature=0.0,
                    max_completion_tokens=args.max_tokens,
                    response_format={"type": "json_object"},
                    messages=[
                        {"role": "system", "content": ocr_sys},
                        {"role": "user", "content": [
                            {"type": "text", "text": f"Transcribe all handwritten responses on {os.path.basename(img_path)} into the JSON keys."},
                            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}", "detail": "high"}},
                        ]},
                    ],
                )
                fields = extract_json_object(resp.choices[0].message.content)
                usage = getattr(resp, "usage", None)
                in_tok = getattr(usage, "prompt_tokens", 0) if usage else 0
                out_tok = getattr(usage, "completion_tokens", 0) if usage else 0
            lat_s = time.perf_counter() - t0
            cost = (in_tok / 1e6) * input_price + (out_tok / 1e6) * output_price
            ref_txt = "\n".join([stu["q1_error"], stu["q1_pid"], stu["q1_gains"], stu["q2_code"], stu["q4_essay"], stu["q5_plot"]])
            hyp_txt = "\n".join([str(fields.get(k, "")) for k in ("q1_error", "q1_pid", "q1_gains", "q2_code", "q4_essay", "q5_plot")])
            cer = normalized_cer(hyp_txt, ref_txt)
            cers.append(cer); tlats.append(lat_s); tcosts.append(cost)
            tot_in += in_tok; tot_out += out_tok
            transcripts.append({
                "student_id": sid,
                "id": stu["id"],
                "photo_file": os.path.basename(img_path),
                "cer_pct": cer,
                "ocr_latency_s": round(lat_s, 3),
                "prompt_tokens": in_tok,
                "completion_tokens": out_tok,
                "cost_usd": round(cost, 6),
                **{k: str(fields.get(k, "")) for k in ("q1_error", "q1_pid", "q1_gains", "q2_code", "q3_chart", "q4_essay", "q5_plot")},
            })
            print(f"{sid:<8} | CER={cer:5.2f}% | lat={lat_s:6.3f}s | tok={in_tok}/{out_tok} | ${cost:.5f}")
        ocr_bundle = {
            "ocr_model": args.model,
            "mean_cer_pct": round(float(np.mean(cers)), 2),
            "mean_ocr_latency_s": round(float(np.mean(tlats)), 3),
            "cost_per_100_usd": round(float(np.mean(tcosts)) * 100.0, 2),
            "total_prompt_tokens": tot_in,
            "total_completion_tokens": tot_out,
            "submissions": transcripts,
        }
        if not args.dry_run:
            with open(args.transcribe_images, "w", encoding="utf-8") as f:
                json.dump(ocr_bundle, f, indent=2)
            print(f"Saved handwritten OCR transcripts to: {args.transcribe_images}")
        else:
            print(f"[DRY RUN] Would save OCR transcripts to: {args.transcribe_images}")
        return

    transcript_map = {}
    if args.transcripts_json:
        with open(args.transcripts_json, "r", encoding="utf-8") as f:
            tr_data = json.load(f)
        for item in tr_data.get("submissions", []):
            transcript_map[item["id"]] = item

    mode_tag = "VISION _PHOTO.png" if args.vision_images else ("OCR-TRANSCRIPTS" if args.transcripts_json else "TEXT PROFILES")
    print("=" * 88)
    print(f"BENCHMARK ({args.model} | mode={mode_tag} | endpoint={endpoint_label} | dry_run={args.dry_run})")
    print(f"Rubric Atoms: {len(rubric_atoms)} | Submissions: {len(STUDENT_PROFILES)}")
    print("=" * 88)
    print(f"{'ID':<8} | {'GT (100)':<8} | {'Pred (100)':<10} | {'Lat. (s)':<8} | {'In Tok':<7} | {'Out Tok':<7} | {'Cost ($)'}")
    print("-" * 88)

    preds_10, gts_10 = [], []
    latencies, costs = [], []
    total_in_tokens, total_out_tokens = 0, 0
    per_student_logs = []

    for idx, stu in enumerate(STUDENT_PROFILES, 1):
        sid = f"STU_{idx:02d}"
        src = transcript_map.get(stu["id"], stu)
        sub_text = (
            f"Q1(a): {src['q1_error']}\nQ1(b): {src['q1_pid']}\nQ1(c): {src['q1_gains']}\n"
            f"Q2 Code:\n{src['q2_code']}\nQ3 Flowchart: {src['q3_chart']}\n"
            f"Q4 Essay: {src['q4_essay']}\nQ5 Plot: {src['q5_plot']}"
        )
        if args.vision_images:
            img_path = photo_path_for(stu["id"])
            if not os.path.exists(img_path):
                raise FileNotFoundError(f"Missing handwritten image: {img_path}")
            sys_prompt, _ = build_prompt(rubric_atoms, "")
            user_text_only = json.dumps({"rubric_atoms": rubric_atoms, "instruction": "Inspect ONLY the attached handwritten student exam image and score every atom in JSON."}, indent=2)
            user_payload = user_text_only  # for dry-run token length estimate
        else:
            sys_prompt, user_payload = build_prompt(rubric_atoms, sub_text)

        t0 = time.perf_counter()
        if args.dry_run:
            # Estimate character-to-token footprint without hitting API
            in_tok = max(len(sys_prompt + user_payload) // 4 + (765 if args.vision_images else 0), 1)
            out_tok = 420
            pred_100 = float(stu["gt"])
        else:
            reasoning_effort = args.reasoning_effort or ("low" if "gpt-oss" in args.model.lower() else None)
            if args.vision_images:
                b64 = encode_image_b64(photo_path_for(stu["id"]))
                user_msg_content = [
                    {"type": "text", "text": user_text_only},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}", "detail": "high"}},
                ]
            else:
                user_msg_content = user_payload
            req_kwargs = {
                "model": args.model,
                "temperature": 0.0,
                "max_completion_tokens": args.max_tokens,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_msg_content},
                ],
            }
            if reasoning_effort:
                req_kwargs["reasoning_effort"] = reasoning_effort

            resp = None
            parsed = None
            for attempt in range(5):
                try:
                    resp = client.chat.completions.create(**req_kwargs)
                    raw_content = resp.choices[0].message.content
                    parsed = extract_json_object(raw_content)
                    break
                except json.JSONDecodeError:
                    if attempt < 4:
                        cur_lim = req_kwargs.get("max_completion_tokens") or req_kwargs.get("max_tokens") or args.max_tokens
                        new_lim = min(int(cur_lim) * 2, 16384)
                        if "max_completion_tokens" in req_kwargs:
                            req_kwargs["max_completion_tokens"] = new_lim
                        elif "max_tokens" in req_kwargs:
                            req_kwargs["max_tokens"] = new_lim
                        print(f"\n[Truncated/empty JSON on {sid}; retrying ({attempt + 1}/4) with token budget={new_lim}...]")
                        time.sleep(2.0)
                        continue
                    raise
                except Exception as exc:
                    err_str = str(exc)
                    err_lower = err_str.lower()
                    if "max_completion_tokens" in err_lower and "max_completion_tokens" in req_kwargs:
                        val = req_kwargs.pop("max_completion_tokens")
                        req_kwargs["max_tokens"] = val
                        continue
                    if "reasoning_effort" in err_lower and "reasoning_effort" in req_kwargs:
                        req_kwargs.pop("reasoning_effort", None)
                        continue
                    if ("response_format" in err_lower or "json_validate_failed" in err_lower) and "response_format" in req_kwargs:
                        req_kwargs.pop("response_format", None)
                        continue
                    if "429" in err_str or "rate_limit" in err_lower or "rate limit" in err_lower:
                        is_daily = ("tokens per day" in err_lower) or ("tpd" in err_lower) or ("requests per day" in err_lower) or ("rpd" in err_lower)
                        if is_daily or attempt >= 4:
                            print(f"\nERROR (429 Rate Limit on {sid} for {args.model}):\n  {err_str}")
                            print("Tip: Try lowering --max-tokens (e.g. --max-tokens 1536), adding --delay-s 30, or running another model from --list-models / local Ollama.")
                            sys.exit(1)
                        hdrs = getattr(getattr(exc, "response", None), "headers", {}) or {}
                        ra = hdrs.get("retry-after") or hdrs.get("Retry-After")
                        wait_s = max(float(ra), 5.0) if ra and str(ra).replace(".", "", 1).isdigit() else (20.0 * (attempt + 1))
                        print(f"\n[Rate limit on {sid}: waiting {wait_s:.0f}s (retry {attempt + 1}/4)... Detail: {err_str[:160]}]")
                        time.sleep(wait_s)
                        continue
                    if "404" in err_str or "model_not_found" in err_lower or "does not exist" in err_lower:
                        print(f"\nERROR: Model '{args.model}' was not found or is deprecated on endpoint: {endpoint_label}")
                        if not base_url:
                            print("Note: No --base-url was passed, so this called OpenAI instead of Groq/Ollama.")
                            print("Pass it on ONE line, e.g.:")
                            print("  python d:/LLMExam/laptop_experiments/measure_cloud_large.py --base-url https://api.groq.com/openai/v1 --model openai/gpt-oss-120b")
                        elif is_local_endpoint(base_url):
                            print("Hint for local Ollama: pull the model first, e.g.: ollama pull " + args.model)
                        print_available_models()
                        sys.exit(1)
                    if "connection" in err_lower or "connect" in err_lower or "10061" in err_str or "refused" in err_lower:
                        print(f"\nERROR: Could not connect to {endpoint_label}.")
                        if is_local_endpoint(base_url):
                            print("Local Ollama does not appear to be running (or is not installed yet).")
                            print("Fix on Windows:")
                            print("  1. Install Ollama from https://ollama.com/download (if not installed)")
                            print("  2. Open PowerShell and start/pull a model:")
                            print(f"       ollama pull {args.model}   (or faster on CPU: ollama pull qwen2.5:1.5b)")
                            print("  3. Ensure Ollama is running (`ollama serve` or tray icon active), then re-run this script.")
                        else:
                            print("Verify your internet connection, proxy settings, and --base-url.")
                        sys.exit(1)
                    raise
            usage = getattr(resp, "usage", None)
            in_tok = getattr(usage, "prompt_tokens", 0) if usage else 0
            out_tok = getattr(usage, "completion_tokens", 0) if usage else 0
            pred_100 = apply_prerequisite_gating(parsed.get("evaluations", []), rubric_atoms)

        lat_s = (time.perf_counter() - t0) + args.ocr_overhead_s
        call_cost = (in_tok / 1e6) * input_price + (out_tok / 1e6) * output_price

        gt_100 = float(stu["gt"])
        preds_10.append(pred_100 / 10.0)
        gts_10.append(gt_100 / 10.0)
        latencies.append(lat_s)
        costs.append(call_cost)
        total_in_tokens += in_tok
        total_out_tokens += out_tok

        per_student_logs.append({
            "student_id": sid,
            "gt_100": gt_100,
            "pred_100": pred_100,
            "latency_s": round(lat_s, 3),
            "prompt_tokens": in_tok,
            "completion_tokens": out_tok,
            "cost_usd": round(call_cost, 6),
        })
        print(f"{sid:<8} | {gt_100:<8.1f} | {pred_100:<10.1f} | {lat_s:<8.3f} | {in_tok:<7d} | {out_tok:<7d} | ${call_cost:.5f}")
        if not args.dry_run and args.delay_s > 0 and idx < len(STUDENT_PROFILES):
            time.sleep(args.delay_s)

    qwk = compute_qwk(preds_10, gts_10, 0, 10)
    pearson = compute_pearson_r(preds_10, gts_10)
    mae_10 = compute_mae(preds_10, gts_10)
    mean_lat = round(float(np.mean(latencies)), 2)
    cost_per_100 = round(float(np.mean(costs)) * 100.0, 2)

    summary = {
        "model": args.model,
        "base_url": endpoint_label,
        "dry_run": args.dry_run,
        "qwk_10pt": qwk,
        "pearson_r": pearson,
        "mae_10pt": mae_10,
        "mean_latency_s": mean_lat,
        "cost_per_100_usd": cost_per_100,
        "total_prompt_tokens": total_in_tokens,
        "total_completion_tokens": total_out_tokens,
        "per_student": per_student_logs,
    }

    print("=" * 88)
    print(f"TABLE II SUMMARY ({'DRY RUN' if args.dry_run else 'LIVE API MEASURED'}):")
    print(f"  QWK (10-pt): {qwk} | Pearson r: {pearson} | MAE (10-pt): {mae_10} | Mean Lat.: {mean_lat}s | Cost/100: ${cost_per_100:.2f}")
    print("=" * 88)

    if not args.dry_run:
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(f"Saved measured metrics to: {out_json}")
    else:
        print(f"Dry-run output path when run live: {out_json}")


if __name__ == "__main__":
    main()

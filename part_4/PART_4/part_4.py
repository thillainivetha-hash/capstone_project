# part4_trackC_end_to_end.py
# Full Part 4 (Track C) end-to-end implementation
# Requirements: requests, joblib, pandas, numpy, jsonschema
# Install: pip install requests joblib pandas numpy jsonschema

import os
import re
import json
import joblib
import requests
import numpy as np
import pandas as pd
from jsonschema import validate, ValidationError
# -------------------------
# Configuration
# -------------------------
API_KEY = os.environ.get("LLM_API_KEY")
API_URL = "https://openrouter.ai/api/v1/chat/completions"
if not API_KEY:
    raise ValueError("Missing API key. Set LLM_API_KEY in environment variable LLM_API_KEY.")

MODEL_PATH = "best_pipeline.pkl"   # Ensure this file exists in the repo
RESULTS_OUTFILE = "part4_task3_end_to_end_results.json"

# Exact system prompt (Track C)
SYSTEM_PROMPT = (
    "You are a structured prediction explainer.\n"
    "Given feature values, a predicted class, and a predicted probability,\n"
    "output only valid JSON with the following fields:\n"
    "{\n"
    '  "prediction_label": "string",\n'
    '  "confidence_level": "low|medium|high",\n'
    '  "top_reason": "string",\n'
    '  "second_reason": "string",\n'
    '  "next_step": "string"\n'
    "}\n"
    "Do not include any text outside of JSON."
)

USER_PROMPT_TEMPLATE = "Features: {features}\nPredicted class: {pred_class}\nPredicted probability: {pred_prob}"

# JSON schema for validation (5 required scalar fields)
EXPLANATION_SCHEMA = {
    "type": "object",
    "properties": {
        "prediction_label": {"type": "string"},
        "confidence_level": {"type": "string", "enum": ["low", "medium", "high"]},
        "top_reason": {"type": "string"},
        "second_reason": {"type": "string"},
        "next_step": {"type": "string"}
    },
    "required": ["prediction_label", "confidence_level", "top_reason", "second_reason", "next_step"],
    "additionalProperties": False
}

FALLBACK_EXPLANATION = {
    "prediction_label": None,
    "confidence_level": None,
    "top_reason": None,
    "second_reason": None,
    "next_step": None
}

# -------------------------
# Task 1: LLM API Setup and Reusable Call Function
# -------------------------
def call_llm(system_prompt, user_prompt, temperature=0.0,max_tokens=512):

    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
        "HTTP-Referer": "http://localhost",   # REQUIRED
        "X-Title": "Capstone Project"         # REQUIRED
    }

    payload = {
        "model": "openai/gpt-3.5-turbo",   # safe model
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        "temperature": temperature
    }

    r = requests.post(API_URL, headers=headers, json=payload)

    print("Status:", r.status_code)   # DEBUG
    print("Response:", r.text[:500])  # DEBUG (first 500 chars)

    try:
        data = r.json()
        return data["choices"][0]["message"]["content"]
    except:
        print("❌ JSON parsing failed")
        return None    
    
# Set to True to run the simple test locally
if __name__ == "__main__":
        print(call_llm(
        "You are a helpful assistant.",
        "Reply with only the word: hello",
        temperature=0.0
    ))
# -------------------------
# Task 4: Guardrails (PII blocking)
# -------------------------
def has_pii(text):
    """
    Returns True if text contains an email or common phone number formats.
    """
    email_pattern = r'[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+'
    phone_pattern = r'\b\d{10}\b|\b\d{3}[-.\s]\d{3}[-.\s]\d{4}\b'
    return bool(re.search(email_pattern, text) or re.search(phone_pattern, text))

def guarded_call_llm(system_prompt, user_prompt, temperature=0.0, max_tokens=512):
    """
    Blocks the call if user_prompt contains PII. Returns (response_text_or_None, guard_status).
    guard_status is 'blocked_pii' or 'called' or 'error'.
    """
    text_to_check = user_prompt if isinstance(user_prompt, str) else json.dumps(user_prompt)
    if has_pii(text_to_check):
        print("Input blocked: PII detected.")
        return None, "blocked_pii"
    resp = call_llm(system_prompt, user_prompt, temperature=temperature, max_tokens=max_tokens)
    if resp is None:
        return None, "error"
    return resp, "called"

# -------------------------
# Task 3: Structured Output Handling helpers
# -------------------------
def parse_and_validate_json(text):
    """
    Strips, parses JSON, validates against EXPLANATION_SCHEMA.
    Returns (parsed_obj_or_fallback, valid_bool, error_message_or_None).
    """
    if text is None:
        return FALLBACK_EXPLANATION, False, "no_response"
    stripped = text.strip()
    try:
        obj = json.loads(stripped)
    except json.JSONDecodeError as e:
        return FALLBACK_EXPLANATION, False, f"json_decode_error: {e}"
    try:
        validate(instance=obj, schema=EXPLANATION_SCHEMA)
        return obj, True, None
    except ValidationError as e:
        return FALLBACK_EXPLANATION, False, f"validation_error: {e.message}"

# -------------------------
# Helper: Confidence mapping (optional)
# -------------------------
def map_confidence_label(prob):
    """
    Map numeric probability to low/medium/high.
    Thresholds: <=0.5 low, >0.5 and <=0.8 medium, >0.8 high
    """
    if prob is None:
        return None
    if prob <= 0.5:
        return "low"
    if prob <= 0.8:
        return "medium"
    return "high"

# -------------------------
# Encoder: replace with your real preprocessing
# -------------------------
# IMPORTANT: This placeholder must be replaced with the exact preprocessing pipeline used in Part 3.
EXACT_COLUMNS = ["Age", "Gender", "family_history", "work_interfere", "benefits"]

def encode_record(features_dict, pipeline=None, exact_columns=EXACT_COLUMNS, fillna_defaults=None):
    """
    Minimal adapter that returns a 1-row DataFrame matching the pipeline's expected columns.
    - If pipeline.feature_names_in_ exists, that order is used.
    - Otherwise exact_columns is used.
    - Missing keys are filled with NaN then replaced by fillna_defaults or sensible defaults.
    Returns a pandas.DataFrame with one row.
    """
    # 1. Determine column order
    cols = None
    if pipeline is not None and hasattr(pipeline, "feature_names_in_"):
        try:
            cols = list(pipeline.feature_names_in_)
        except Exception:
            cols = None
    if cols is None:
        cols = list(exact_columns)

    # 2. Build row with NaNs for missing keys
    row = {c: features_dict.get(c, np.nan) for c in cols}
    df = pd.DataFrame([row], columns=cols)

    # 3. Apply fillna defaults
    if fillna_defaults is None:
        fillna_defaults = {}
        for c in df.columns:
            if pd.api.types.is_numeric_dtype(df[c]):
                fillna_defaults[c] = 0
            else:
                fillna_defaults[c] = "missing"

    for c, v in fillna_defaults.items():
        if c in df.columns:
            df[c] = df[c].fillna(v)

    return df
# Load model
# -------------------------
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model file not found at {MODEL_PATH}. Place your serialized pipeline there.")
pipeline = joblib.load(MODEL_PATH)
print("Loaded pipeline type:", type(pipeline))
print("Has feature_names_in_:", hasattr(pipeline, "feature_names_in_"))
print("feature_names_in_:", getattr(pipeline, "feature_names_in_", None))
print("Has named_steps:", hasattr(pipeline, "named_steps"))
if hasattr(pipeline, "named_steps"):
    print("named_steps keys:", pipeline.named_steps.keys())


# -------------------------
# Task 5: Demonstration end-to-end (three inputs, two temperatures)
# -------------------------
# Handcrafted inputs (3) — replace with realistic values
inputs = [
    {"Age": 30, "Gender": "Male", "family_history": "Yes", "work_interfere": "Often", "benefits": "Yes"},
    {"Age": 45, "Gender": "Female", "family_history": "No", "work_interfere": "Rarely", "benefits": "No"},
    {"Age": 25, "Gender": "Other", "family_history": "Yes", "work_interfere": "Sometimes", "benefits": "Not sure"}
]

results = []

# Optional: PII guardrail demonstration (two tests)
print("=== PII guardrail demonstration ===")
test_with_email = "Features: {'Age':30, 'email':'alice@example.com'}\nPredicted class: Yes\nPredicted probability: 0.9"
test_no_pii = "Features: {'Age':30, 'Gender':'Male'}\nPredicted class: Yes\nPredicted probability: 0.9"
print("Test input with email (expected: blocked):")
_ , status = guarded_call_llm(SYSTEM_PROMPT, test_with_email, temperature=0.0)
print("Guard status:", status)
print()
print("Test input without PII (expected: call or error if API/model missing):")
resp_demo, status_demo = guarded_call_llm(SYSTEM_PROMPT, test_no_pii, temperature=0.0)
print("Guard status:", status_demo)
print("Demo response (may be None if API not reachable):", resp_demo)
print("=== End PII demo ===\n")

for rec in inputs:
    entry = {
        "input": rec,
        "predicted_class": None,
        "predicted_prob": None,
        "llm_temp0_raw": None,
        "llm_temp0_parsed": None,
        "llm_temp0_valid": False,
        "llm_temp0_error": None,
        "llm_temp07_raw": None,
        "llm_temp07_parsed": None,
        "llm_temp07_valid": False,
        "llm_temp07_error": None,
        "guard_temp0": None,
        "guard_temp07": None
    }

    # Encode
    try:
        model_input = encode_record(rec, pipeline=pipeline)
    except Exception as e:
        entry["llm_temp0_error"] = f"encode_error: {e}"
        entry["llm_temp07_error"] = f"encode_error: {e}"
        entry["guard_temp0"] = "not_called"
        entry["guard_temp07"] = "not_called"
        results.append(entry)
        print("Encoding error for input:", rec, "Error:", e)
        continue

    # Predict
    try:
        pred = pipeline.predict(model_input)[0]
        proba_arr = pipeline.predict_proba(model_input)[0]
        pred_prob = float(proba_arr.max())
    except Exception as e:
        entry["llm_temp0_error"] = f"predict_error: {e}"
        entry["llm_temp07_error"] = f"predict_error: {e}"
        entry["guard_temp0"] = "not_called"
        entry["guard_temp07"] = "not_called"
        results.append(entry)
        print("Prediction error for input:", rec, "Error:", e)
        continue

    entry["predicted_class"] = int(pred)
    entry["predicted_prob"] = float(pred_prob)

    # Build user prompt
    user_prompt = USER_PROMPT_TEMPLATE.format(features=rec, pred_class=pred, pred_prob=pred_prob)

    # Call at temperature 0.0
    raw0, guard0 = guarded_call_llm(SYSTEM_PROMPT, user_prompt, temperature=0.0)
    entry["guard_temp0"] = guard0
    entry["llm_temp0_raw"] = raw0
    parsed0, valid0, err0 = parse_and_validate_json(raw0)
    entry["llm_temp0_parsed"] = parsed0
    entry["llm_temp0_valid"] = valid0
    entry["llm_temp0_error"] = err0

    # Call at temperature 0.7
    raw07, guard07 = guarded_call_llm(SYSTEM_PROMPT, user_prompt, temperature=0.7)
    entry["guard_temp07"] = guard07
    entry["llm_temp07_raw"] = raw07
    parsed07, valid07, err07 = parse_and_validate_json(raw07)
    entry["llm_temp07_parsed"] = parsed07
    entry["llm_temp07_valid"] = valid07
    entry["llm_temp07_error"] = err07

    results.append(entry)

    # Print per-input summary
    print("=== Input ===")
    print(json.dumps(rec, ensure_ascii=False))
    print("Predicted class:", pred, "Predicted prob:", pred_prob)
    print("--- Temp 0.0 ---")
    print("Guard:", guard0)
    print("Raw response:", raw0)
    print("Valid JSON:", valid0, "Error:", err0)
    print("Parsed:", parsed0)
    print("--- Temp 0.7 ---")
    print("Guard:", guard07)
    print("Raw response:", raw07)
    print("Valid JSON:", valid07, "Error:", err07)
    print("Parsed:", parsed07)
    print("---------------\n")

def convert_numpy(obj):
    import numpy as np
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)
# Save results
with open(RESULTS_OUTFILE, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False, default=convert_numpy)
print(f"Results saved to {RESULTS_OUTFILE}")

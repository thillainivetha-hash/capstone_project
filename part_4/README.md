# Part 4 — LLM-Powered Feature: Structured Extraction, Tabular Batch Scoring, and Model Prediction Explanation

## Overview
This part demonstrates how to layer an LLM-powered feature on top of the data work completed in earlier parts. The goal is to showcase prompt engineering, structured output handling, and basic safety guardrails.

## Key Components
- **Pipeline Setup**: A scikit-learn pipeline with preprocessing (`SimpleImputer`, `StandardScaler`) and a `RandomForestClassifier`.
- **LLM Integration**: Public LLM API accessed via `requests` library. Responses are structured in JSON format.
- **Guardrails**: Basic safety checks to block PII (e.g., email addresses) before sending inputs to the LLM.
- **Structured Output**: Predictions are wrapped with explanations including:
  - `prediction_label`
  - `confidence_level`
  - `top_reason`
  - `second_reason`
  - `next_step`

## Workflow
1. **Input Preparation**: User provides demographic and workplace factors (Age, Gender, family_history, work_interfere, benefits).
2. **Model Prediction**: Pipeline predicts treatment outcome (binary classification).
3. **LLM Layer**: LLM generates structured explanations for predictions.
4. **Guardrail Enforcement**: Inputs containing PII are blocked.
5. **Results Storage**: Outputs saved to `part4_task3_end_to_end_results.json`.

## Example
### Input
```json
{"Age": 30, "Gender": "Male", "family_history": "Yes", "work_interfere": "Often", "benefits": "Yes"}
```


### Temperature Choice
- **Temperature = 0.0** → deterministic, schema-consistent JSON outputs.  
- **Temperature = 0.7** → introduces variability in explanations (different phrasing, emphasis).  
- Rationale: For structured tasks, `temp=0.0` ensures reproducibility; `temp=0.7` demonstrates flexibility.

## Structured Output Validation
- Each LLM response is parsed as JSON.  
- Validation checks:
  - Correct schema fields present.  
  - Valid confidence levels (`low`, `medium`, `high`).  
  - No extraneous text outside JSON.  
- Invalid outputs are flagged; valid outputs are saved to `part4_task3_end_to_end_results.json`.

## Demonstration Table

| Input | LLM Output (temp=0.0) | LLM Output (temp=0.7) | Validation |
|-------|------------------------|------------------------|------------|
| Age=30, Male, family_history=Yes, work_interfere=Often | `{"prediction_label":"0","confidence_level":"medium","top_reason":"Age is 30","second_reason":"Work interference is often","next_step":"Further analysis may be needed to increase confidence"}` | `{"prediction_label":"0","confidence_level":"medium","top_reason":"Age","second_reason":"work_interfere","next_step":"Further analyze the impact of family history and benefits on the prediction"}` | Pass |
| Age=45, Female, family_history=No, work_interfere=Rarely | `{"prediction_label":"0","confidence_level":"medium","top_reason":"Age","second_reason":"Gender","next_step":"Further analysis may be needed to improve prediction accuracy."}` | `{"prediction_label":"0","confidence_level":"medium","top_reason":"Age and Gender","second_reason":"Family history and Work interfere","next_step":"Further analysis may be needed due to moderate confidence level"}` | Pass |
| Age=25, Other, family_history=Yes, work_interfere=Sometimes | `{"prediction_label":"0","confidence_level":"medium","top_reason":"Age is relatively young","second_reason":"Family history of mental health issues","next_step":"Further investigate work interference"}` | `{"prediction_label":"0","confidence_level":"medium","top_reason":"Age","second_reason":"family_history","next_step":"Further evaluate the impact of work interference and benefits on the prediction"}` | Pass |

## Guardrail Test Results
- **PII Input (email)** → Blocked.  
  - Status: `blocked_pii`  
  - No LLM call made.  
- **Non-PII Input** → Passed through.  
  - Status: `called`  
  - Valid JSON explanation returned.  

## Conclusion
Part 4 successfully integrates an LLM layer for interpretability:
- Deterministic structured outputs at `temp=0.0`.  
- Flexible explanations at `temp=0.7`.  
- Guardrails prevent unsafe inputs.  
- Results validated and stored for reproducibility.  

This completes the project by bridging predictive modeling with **responsible AI practices**: interpretability, safety, and structured output handling.

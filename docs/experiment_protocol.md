# Experiment Protocol

## Medical Vision & Diagnostics

---

## Four Experimental Conditions

All four experiments use:
- The **same test cases**
- The **same model** (`gemini-2.5-flash`)
- The **same temperature** (`0.1`)
- **Only the workflow condition changes**

---

## Experiment A — Direct Baseline

```
X-ray Image → [Single Gemini Call] → Report
```

- No clinical history provided
- No structured workflow
- Baseline to measure raw model capability
- Expected: highest hallucination rate

---

## Experiment B — Context-Aware Baseline

```
X-ray Image + Clinical History → [Single Gemini Call] → Report
```

- Clinical history provided directly with image
- No structured workflow
- Tests whether context helps or introduces biases
- Supports misleading-history sub-experiment

---

## Experiment C — Structured Observation

```
X-ray Image → [Stage 1: Observation] → [Stage 2: Anatomy] → Report
```

- Structured visual extraction before report
- No clinical history
- Tests whether structure reduces hallucinations

---

## Experiment D — Proposed Framework (Full)

```
X-ray Image + Clinical History
  → [Stage 1: Observation]
  → [Stage 2: Localization]
  → [Stage 3: Clinical Context]
  → [Stage 4: Verification]
  → [Stage 5: Report Generation]
```

- Complete five-stage workflow
- Full clinical context integration
- Verification before report generation
- Expected: lowest hallucination rate

---

## Data Saved Per Experiment Run

```json
{
  "case_id": "string",
  "experiment_condition": "A | B | C | D",
  "domain": "chest | fracture",
  "model_id": "gemini-2.5-flash",
  "model_version": "logged at runtime",
  "prompt_version": "v1.0",
  "temperature": 0.1,
  "history_source": "real | simulated | absent",
  "raw_model_response": "...",
  "parsed_response": {},
  "generated_report": "...",
  "verification_results": {},
  "execution_timestamp": "ISO-8601",
  "api_errors": null,
  "stage_timings": {}
}
```

---

## Reproducibility Notes

> ⚠️ Low temperature does NOT guarantee deterministic outputs.  
> A subset of cases (≥20) will be run 3× each to estimate output variability.

- All prompt templates are versioned in `backend/ai/prompts.py`
- Model identifier is logged at runtime (not assumed)
- Random seeds are set where applicable in evaluation code

---

## Evaluation Protocol

1. All metrics are computed from **actual experiment outputs only**
2. Test set annotations are compared to model outputs — never modified
3. Human evaluation is preferred for report quality; automated metrics are clearly labelled as proxy
4. Results for chest and fracture domains are reported **separately**
5. Paired statistical analysis is used to compare conditions A–D

---

*This document will be finalized after Phase 9 experiment implementation.*

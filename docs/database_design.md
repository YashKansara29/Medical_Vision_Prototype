# Database Design & Architecture Documentation

> **Medical Vision & Diagnostics**: A Structured Evidence-Based Framework for Reliable X-Ray Report Generation  
> **Phase**: 4 — Database Design & Implementation  
> **Implementation Modules**: `backend/database/models.py`, `backend/database/connection.py`, `backend/database/crud.py`  

---

## 1. Executive Summary & Design Rationale

The database architecture is designed to support academic multimodal AI research, reproducible experimentation, and evidence-grounded report generation. 

Standard database designs for medical imaging often store only raw images and final report strings. In contrast, this research database enforces **granular clinical provenance**:
1. **Clinical Context Provenance**: Because benchmark datasets (VinDr-CXR and FracAtlas) do not supply longitudinal patient medical records, simulated histories used in prompt engineering are explicitly tagged as `simulated` (vs. `real` or `none`).
2. **Localization Provenance**: Spatial coordinates must strictly differentiate radiologist `ground_truth_reference` bounding boxes from multimodal `model_prediction` detections.
3. **Claim-Level Evidence Verification**: AI-generated findings are broken into discrete verifiable claims with recorded evidence statuses (`supported`, `unsupported`, `partially_supported`) and spatial concordance.
4. **Experiment Traceability**: Every analysis logs `model_version`, `prompt_version`, and `experiment_condition`, enabling automated metric aggregation across ablation studies.

---

## 2. Entity-Relationship (ER) Diagram

```mermaid
erDiagram
    CASES ||--o{ IMAGES : "has"
    CASES ||--o{ CLINICAL_HISTORIES : "has"
    CASES ||--o{ ANALYSES : "evaluates"
    CASES ||--o{ EXPERIMENT_RESULTS : "evaluated_in"

    ANALYSES ||--o{ LOCALIZATIONS : "identifies"
    ANALYSES ||--o{ VERIFICATIONS : "verifies"
    ANALYSES ||--o{ REPORTS : "generates"

    EXPERIMENTS ||--o{ EXPERIMENT_RESULTS : "produces"

    CASES {
        string case_id PK "UUID"
        string domain "chest | fracture"
        datetime created_at "UTC timestamp"
        string status "pending | processing | completed | error"
    }

    IMAGES {
        string image_id PK "UUID"
        string case_id FK "References CASES"
        string file_path "Path to processed 8-bit PNG"
        string image_format "PNG | DICOM | JPEG"
        int width "Canvas width (e.g. 1024)"
        int height "Canvas height (e.g. 1024)"
        string metadata_json "DICOM/technical metadata JSON"
    }

    CLINICAL_HISTORIES {
        string history_id PK "UUID"
        string case_id FK "References CASES"
        string history_text "Patient presentation note"
        string source_type "real | simulated | none"
    }

    ANALYSES {
        string analysis_id PK "UUID"
        string case_id FK "References CASES"
        string model_version "e.g. gemini-2.5-flash"
        string prompt_version "e.g. v1.0-structured"
        string experiment_condition "baseline | with_history | verified"
        string raw_response "Raw API response text"
        datetime created_at "UTC timestamp"
    }

    LOCALIZATIONS {
        string localization_id PK "UUID"
        string analysis_id FK "References ANALYSES"
        string anatomy "Anatomical or finding target"
        string laterality "left | right | bilateral | none"
        string coordinates "JSON [xmin, ymin, xmax, ymax]"
        string source_type "ground_truth_reference | model_prediction"
    }

    VERIFICATIONS {
        string verification_id PK "UUID"
        string analysis_id FK "References ANALYSES"
        string claim "Assertion being verified"
        string evidence_status "supported | unsupported | partially_supported"
        string localization_status "concordant | discordant | not_applicable"
        string verification_method "Method used for verification"
    }

    REPORTS {
        string report_id PK "UUID"
        string analysis_id FK "References ANALYSES"
        string report_text "Final structured clinical report"
        string uncertainty_notes "Diagnostic caveats & recommendations"
    }

    EXPERIMENTS {
        string experiment_id PK "UUID"
        string condition "Ablation or experimental condition"
        string configuration "JSON hyperparameters and prompt template"
        datetime execution_time "UTC timestamp"
    }

    EXPERIMENT_RESULTS {
        string result_id PK "UUID"
        string experiment_id FK "References EXPERIMENTS"
        string case_id FK "References CASES"
        string metric_name "e.g. iou_localization, hallucination_score"
        float metric_value "Quantitative score"
    }
```

---

## 3. Entity Specifications & Field Descriptions

### 3.1 `cases`
The root aggregate entity representing a patient imaging encounter.
- `case_id` (VARCHAR PK, Indexed): Unique UUID identifier.
- `domain` (VARCHAR, Indexed): `chest` (thoracic findings) or `fracture` (musculoskeletal trauma).
- `created_at` (DATETIME, Indexed): Ingestion timestamp.
- `status` (VARCHAR, Indexed): `pending`, `processing`, `completed`, or `error`.

### 3.2 `images`
Stores file location and native technical metadata.
- `image_id` (VARCHAR PK, Indexed): Unique UUID.
- `case_id` (VARCHAR FK $\to$ `cases.case_id`, Cascading Delete).
- `file_path` (VARCHAR): Relative path to normalized 8-bit letterboxed image.
- `image_format` (VARCHAR): Source image format (PNG, DICOM, JPEG).
- `width`, `height` (INTEGER): Canvas dimensions.
- `metadata_json` (TEXT): Encoded DICOM attributes (WindowCenter, WindowWidth, RescaleSlope, PixelSpacing).

### 3.3 `clinical_histories`
Stores presentation context with strict provenance tracking.
- `history_id` (VARCHAR PK, Indexed): Unique UUID.
- `case_id` (VARCHAR FK $\to$ `cases.case_id`, Cascading Delete).
- `history_text` (TEXT): Clinical history note.
- `source_type` (VARCHAR, Indexed): `real`, `simulated`, or `none`.

### 3.4 `analyses`
Execution pass of a multimodal AI pipeline.
- `analysis_id` (VARCHAR PK, Indexed): Unique UUID.
- `case_id` (VARCHAR FK $\to$ `cases.case_id`, Cascading Delete).
- `model_version` (VARCHAR): Foundation model identifier (`gemini-2.5-flash`).
- `prompt_version` (VARCHAR): Version of prompt template used (`v1.0-structured`).
- `experiment_condition` (VARCHAR, Indexed): Condition label (`baseline`, `with_history`, `with_evidence_verification`).
- `raw_response` (TEXT): Raw multimodal API text/JSON response for debugging and parsing audits.
- `created_at` (DATETIME, Indexed): Execution timestamp.

### 3.5 `localizations`
Spatial evidence boxes and polygons.
- `localization_id` (VARCHAR PK, Indexed): Unique UUID.
- `analysis_id` (VARCHAR FK $\to$ `analyses.analysis_id`, Cascading Delete).
- `anatomy` (VARCHAR, Indexed): Finding or anatomy name (e.g. "Cardiomegaly", "Distal Radius Fracture").
- `laterality` (VARCHAR): `left`, `right`, `bilateral`, `none`, `unknown`.
- `coordinates` (TEXT): JSON array `[xmin, ymin, xmax, ymax]` or polygon vertex pairs.
- `source_type` (VARCHAR, Indexed): `ground_truth_reference` (radiologist label) or `model_prediction` (multimodal detection).

### 3.6 `verifications`
Claim-level verification results.
- `verification_id` (VARCHAR PK, Indexed): Unique UUID.
- `analysis_id` (VARCHAR FK $\to$ `analyses.analysis_id`, Cascading Delete).
- `claim` (TEXT): Individual clinical assertion extracted from draft report.
- `evidence_status` (VARCHAR, Indexed): `supported`, `unsupported`, `partially_supported`, `inconclusive`.
- `localization_status` (VARCHAR): `concordant`, `discordant`, `not_applicable`.
- `verification_method` (VARCHAR): Verification mechanism (`vlm_roi_reinspection`, `rule_crosscheck`).

### 3.7 `reports`
Final structured diagnostic report.
- `report_id` (VARCHAR PK, Indexed): Unique UUID.
- `analysis_id` (VARCHAR FK $\to$ `analyses.analysis_id`, Cascading Delete).
- `report_text` (TEXT): Structured report sections (Findings, Impression, Recommendations).
- `uncertainty_notes` (TEXT): Caveats, image quality limitations, and recommended follow-up imaging.

### 3.8 `experiments` & `experiment_results`
Ablation and comparative benchmark records.
- `experiment_id` (VARCHAR PK, Indexed): Unique UUID.
- `condition` (VARCHAR, Indexed): Experimental test condition.
- `configuration` (TEXT): JSON hyperparameters (temperature, prompt, threshold).
- `result_id` (VARCHAR PK, Indexed): Unique UUID.
- `metric_name` (VARCHAR, Indexed): Metric evaluated (`iou_localization`, `hallucination_score`, `bleu`, `clinical_correctness`).
- `metric_value` (FLOAT, Indexed): Quantitative metric value.

---

## 4. SQLite Foreign Key Integrity & Pragma

SQLite disables foreign key constraint checking by default. If unhandled, this allows orphaned child records and silences cascading deletes.

To guarantee relational integrity, [`backend/database/connection.py`](file:///c:/Users/YASH/Desktop/MY%20PROGRMS/Medical%20Vision%20RM/backend/database/connection.py) registers an event listener on the SQLAlchemy engine:
```python
@event.listens_for(Engine, "connect")
def set_sqlite_pragma(dbapi_connection, connection_record):
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.close()
```
This guarantees:
1. Attempting to insert an image, analysis, or report with an invalid parent foreign key immediately raises an `IntegrityError`.
2. Deleting a `Case` automatically cascades and deletes all associated images, clinical history, analyses, localizations, verifications, and reports.

---

## 5. Non-Destructive Initialization

The `init_db()` routine uses `SQLModel.metadata.create_all(bind=engine)`.
- **Idempotent**: Tables that already exist are preserved intact.
- **Safe Development**: The database file `medical_vision.db` is never dropped or deleted automatically.

---

## 6. Verification and Testing

The database implementation is tested in [`tests/test_database.py`](file:///c:/Users/YASH/Desktop/MY%20PROGRMS/Medical%20Vision%20RM/tests/test_database.py):
- **10 database unit tests** passing with 100% success rate:
  1. `test_connection_and_table_creation`: Confirms all 9 tables are created.
  2. `test_case_crud_operations`: Validates create, read, status update, and domain filtering.
  3. `test_image_creation_and_metadata`: Tests image attachment and JSON metadata dictionary conversion.
  4. `test_clinical_history_source_type_provenance`: Tests real vs. simulated history tracking.
  5. `test_analysis_and_localization_tracking`: Tests separation of ground-truth reference vs. model prediction localizations.
  6. `test_verification_and_report_lifecycle`: Tests claim verification and report generation.
  7. `test_experiment_and_metric_results`: Tests experiment configuration and quantitative metric logging.
  8. `test_foreign_key_constraint_enforcement`: Confirms `PRAGMA foreign_keys = ON` rejects orphaned inserts.
  9. `test_cascading_deletes`: Confirms deleting a case cleanly cascades across all child tables.
  10. `test_persistence_across_restart`: Simulates application restart and verifies persistent relational integrity.
- **64 total unit tests** passing across the full repository.

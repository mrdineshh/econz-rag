# Econz Grounded RAG Pitch & Innovation Engine

**An anti-hallucination sales intelligence and autonomous innovation engine** that retrieves grounded evidence from a curated enterprise document corpus and generates personalized pitch briefs, email drafts, slide summaries, and genuinely novel business applications - with every claim traceable to source documents.

---

## Table of Contents

1. [What This System Does](#1-what-this-system-does)
2. [The Grounded Innovation Engine (Modules 1–10)](#2-the-grounded-innovation-engine-modules-110)
3. [End-to-End Pipeline Architecture & Flow](#3-end-to-end-pipeline-architecture--flow)
4. [The 5 Epistemic Tiers (Grounding vs. Ideation Contract)](#4-the-5-epistemic-tiers-grounding-vs-ideation-contract)
5. [Three-Tier Confidence System (Retrieval Router)](#5-three-tier-confidence-system-retrieval-router)
6. [Project Structure](#6-project-structure)
7. [Tech Stack](#7-tech-stack)
8. [Prerequisites](#8-prerequisites)
9. [Local Setup](#9-local-setup)
10. [Environment Variables](#10-environment-variables)
11. [Running Locally](#11-running-locally)
12. [Document Ingestion](#12-document-ingestion)
13. [API Reference](#13-api-reference)
14. [Testing & Verification](#14-testing--verification)
15. [Production Evaluation & Calibration Benchmarks (Module 10)](#15-production-evaluation--calibration-benchmarks-module-10)
16. [Frontend](#16-frontend)
17. [Cloud Deployment (Google Cloud Run)](#17-cloud-deployment-google-cloud-run)
18. [Confidence Tag Reference](#18-confidence-tag-reference)
19. [Troubleshooting](#19-troubleshooting)

---

## 1. What This System Does

The Econz RAG Pitch & Innovation Engine takes a plain-English sales scenario or ideation request (e.g., *"In commercial banking, adapt our streaming fraud scoring engine to monitor relationship manager portfolio liquidity velocity in real time"*) and returns a structured, source-backed pitch with verifiable capability provenance.

### Core Capabilities

| Output | Description |
|---|---|
| **Grounded Pitch Brief** | Multi-section narrative with verified source building blocks and citations (`[DOC-ID]`). |
| **Grounded Innovation Pitch** | Genuinely new business applications synthesized from verified Econz technical primitives without copying existing case studies. |
| **Personalized Email Draft** | Sectioned outreach (subject, intro, problem/solution, closing CTA) ready for prospect delivery. |
| **Slide Presentation & Summary** | One-slide executive summary card and automated `.pptx` deck generation. |
| **Observable Innovation Trace** | Programmatic end-to-end audit trace (`InnovationTrace`) exposing every candidate, novelty check, grounding score, and claim classification. |
| **Multi-Tier Confidence Tags** | Inline tags disclosing whether statements are `[Grounded: DOC_ID]`, `[Domain pattern]`, `[Adapted from]`, or `[Generated]`. |

---

## 2. The Grounded Innovation Engine (Modules 1–10)

The engine transitions the system from **case-study copying** to **autonomous grounded innovation reasoning**:

| Module | Component | File | Role & Key Function |
|---|---|---|---|
| **Module 1** | **Structured Evidence Analyzer** | `src/generation/evidence_analyzer.py` | Extracts atomic capabilities, mechanisms, workflows, proof points, and document IDs from raw chunks. |
| **Module 2** | **Capability & Pattern Mapper** | `src/generation/capability_mapper.py` | Maps atomic evidence into cross-source patterns, relationships, and reusable primitives (`CapabilityMap`). |
| **Module 3** | **Innovation Engine** | `src/generation/innovation_engine.py` | Synthesizes 5–10 diverse `InnovationCandidate` concepts applying grounded capabilities to new problems or industries. |
| **Module 4** | **Novelty Checker** | `src/generation/novelty_checker.py` | Evaluates candidates into 5 tiers: `EXISTING`, `REPHRASED`, `ADAPTED`, `EXTENDED`, `NEW`. Flags superficial rephrasing. |
| **Module 5** | **Grounding Validator** | `src/generation/grounding_validator.py` | Validates cited capabilities against source evidence; flags ungrounded metrics, fake customers, and fake certifications. |
| **Module 6** | **Candidate Selector** | `src/generation/candidate_selector.py` | 6-factor composite ranker (Relevance: 25%, Grounding: 25%, Fit: 15%, Novelty: 15%, Value: 10%, Plausibility: 10%). Selects 1 Primary + 0–2 Alternatives. |
| **Module 7** | **Final Generation Integration** | `src/generation/generator.py` | Bridges selected candidates directly into user-facing pitch deliverables with live Gemini Flash and deterministic fallback. |
| **Module 8** | **End-to-End Evaluation** | `src/evaluation/innovation_evaluator.py` | Multi-dimensional scoring, Jaccard vocabulary overlap detection, and initial calibration reporting. |
| **Module 9** | **Observability & Explainability** | `src/generation/innovation_trace.py` | Generates `InnovationTrace` with 5-tier claim audit (`VERIFIED_SOURCE_CLAIM`, `DOMAIN_REASONING`, `PROPOSED_IDEA`, `ASSUMPTION`, `UNSUPPORTED_CLAIM`). |
| **Module 10** | **Production-Style Evaluation** | `src/evaluation/production_evaluator.py` | Evaluates 24 enterprise scenarios across 15 categories (A–O), computes Grounded Innovation Rate, and provides 9-stage failure attribution. |

---

## 3. End-to-End Pipeline Architecture & Flow

```mermaid
flowchart TD
    UR[User Request & Prospect Intel] --> CL[Classifier: SYNTHESIS / GENERATE / CONSULT / CHAT]
    CL --> RR[RAG Retrieval & CrossEncoder Reranking]
    RR --> VG{Retrieval Router: MATCH / TOPIC_COVERED / NO_MATCH}
    
    VG -->|MATCH or TOPIC_COVERED| M1[Module 1: Evidence Analyzer]
    M1 -->|SourceEvidence| M2[Module 2: Capability & Pattern Mapper]
    M2 -->|CapabilityMap| M3[Module 3: Innovation Engine]
    M3 -->|5-10 Candidates| M4[Module 4: Novelty Checker]
    M4 -->|Evaluated Novelty| M5[Module 5: Grounding Validator]
    M5 -->|Validated Grounding| M6[Module 6: Candidate Selector]
    M6 -->|Primary + Alternatives| M7[Module 7: Final Generation]
    M7 --> M9[Module 9: Observability & Innovation Trace]
    
    VG -->|NO_MATCH| FB[Qualitative Fallback / Out-of-Domain Path]
    FB --> M9
    
    M9 --> RES[GenerationResult]
    RES --> UI[React Web UI & Export Renderers: PPTX, EML]

    subgraph Production Quality & Calibration Layer
        M8[Module 8: Evaluation Runner]
        M10[Module 10: Production Evaluator & Failure Attribution]
    end
```

### How the Flow Works in Practice

1. **Query & Classification**: The user provides a prompt and optional prospect info. The Classifier detects intent (`SYNTHESIS`, `GENERATE`, `CONSULT`, `CHAT`).
2. **Hybrid Retrieval & Reranking**: Qdrant (dense vectors) and Cloud SQL Postgres (keyword metadata; SQLite in tests) retrieve candidate chunks; the local CrossEncoder (`ms-marco-MiniLM-L6-v2`) re-ranks them.
3. **Evidence Decomposition (Module 1)**: Chunks are distilled into atomic capabilities, mechanisms, workflows, proof points, and citations.
4. **Pattern Mapping (Module 2)**: Primitives are linked into cross-source relationship graphs.
5. **Innovation Brainstorming (Module 3)**: The engine generates 5–10 novel application candidates across target buyers and workflows.
6. **Novelty Verification (Module 4)**: Anti-copying algorithms check candidates against existing use cases to prevent superficial rephrasing.
7. **Grounding Validation (Module 5)**: Ensures all claimed Econz capabilities are backed by real retrieved documents (`[DOC-ID]`). Ungrounded metrics or fake customers are flagged.
8. **Candidate Selection (Module 6)**: Multi-factor composite ranking selects the best **Primary Candidate** and up to 2 **Diverse Alternatives**.
9. **Final Generation (Module 7)**: Live Gemini Flash (or offline deterministic fallback) produces the pitch brief, email draft, and slide summary based on the primary candidate.
10. **Audit & Tracing (Module 9)**: Generates a complete, inspectable `InnovationTrace` with 0 extra LLM calls.
11. **Production Calibration (Module 10)**: Validates performance across 24 production scenarios (Categories A–O).

---

## 4. The 5 Epistemic Tiers (Grounding vs. Ideation Contract)

The engine strictly preserves the boundary between verified facts and creative synthesis:

```
+-----------------------------------------------------------------------------------+
| 1. SOURCE FACT            Proven Econz capabilities with verified source_doc_ids  |
| 2. DOMAIN KNOWLEDGE       General industry/buyer context (allowed, un-cited)      |
| 3. CREATIVE INFERENCE     Logical reasoning connecting primitives to new problems |
| 4. PROPOSED IDEA          Novel application workflow (never labeled as existing)  |
| 5. UNSUPPORTED CLAIM      PROHIBITED: fake metrics, ROI, customers, certs         |
+-----------------------------------------------------------------------------------+
```

### Core Invariant
> **Novel Idea != Hallucination.**  
> A proposed application can be completely absent from RAG and still be valid if its underlying Econz technical primitives are verified and cited (`[DOC-ID]`). The system explicitly presents new workflows as **PROPOSED IDEAS**, never falsely turning proposals into historical facts.

---

## 5. Three-Tier Confidence System (Retrieval Router)

Every query is classified by the **Retrieval Router** before generation:

### Tier 1 - `MATCH` Grounded
A retrieved document **directly matches** the request (same topic and vertical).
- Exact facts, numbers, and client names from the document are usable.
- Tags shown: `[Grounded: DOC_ID]`

### Tier 2 - `TOPIC_COVERED` Adapted
No single document matches the exact ask, but **3 or more documents share the vertical or topic**.
- Cross-vertical adaptation is tagged `[Adapted from: DOC_ID (source_vertical) -> REQUESTED_VERTICAL]`.
- Tags shown: `[Domain pattern: ...]`, `[Adapted from: ...]`

### Tier 3 - `NO_MATCH` Generated
The topic has little or no corpus coverage.
- Pure qualitative reasoning; no specific figures invented.
- Tags shown: `[Generated]`

### Vertical Gate Check
The router enforces a **strict vertical hard gate**: topic similarity alone cannot compensate for a buyer vertical mismatch.
```
Query: "AI fraud detection pitch for a credit union"
Top retrieved doc: fintech_startup case study on fraud detection
Verdict: TOPIC_COVERED (not MATCH) - vertical mismatch detected
Output: Adapted draft for credit unions, tagged [Adapted from: ...]
```

---

## 6. Project Structure

```
RAG-LLM/
├── api/
│   └── server.py                       # FastAPI application & endpoints
├── src/
│   ├── generation/
│   │   ├── pipeline.py                 # End-to-end orchestration pipeline
│   │   ├── generator.py                # Gemini LLM caller, schema validator, fallback
│   │   ├── prompt_builder.py           # Dual-tier system & user prompt templates
│   │   ├── classifier.py               # Intent classifier (SYNTHESIS, GENERATE, CHAT)
│   │   ├── retrieval_router.py         # 3-tier retrieval router (MATCH, TOPIC_COVERED, NO_MATCH)
│   │   ├── evidence_analyzer.py        # Module 1: Structured Evidence Analyzer
│   │   ├── capability_mapper.py        # Module 2: Capability & Pattern Mapper
│   │   ├── innovation_engine.py        # Module 3: Innovation Candidate Generator
│   │   ├── novelty_checker.py          # Module 4: 5-Tier Novelty Classification
│   │   ├── grounding_validator.py      # Module 5: Grounding & Hallucination Validator
│   │   ├── candidate_selector.py       # Module 6: Multi-Factor Candidate Selector
│   │   └── innovation_trace.py         # Module 9: Observability & Claim Auditor
│   ├── evaluation/
│   │   ├── innovation_evaluator.py     # Module 8: End-to-End Evaluation Runner
│   │   └── production_evaluator.py     # Module 10: Production Evaluator & Failure Attribution
│   ├── retrieval/
│   │   ├── retriever.py                # Qdrant + SQLite/Postgres hybrid retrieval
│   │   ├── reranker.py                 # CrossEncoder local re-ranker
│   │   ├── embedder.py                 # Google text-embedding-004 wrapper
│   │   └── searcher.py                 # High-level search interface
│   ├── ingestion/
│   │   ├── ingestion_pipeline.py       # PDF/PPTX/Web ingestion pipeline
│   │   ├── chunker.py                  # Semantic/sliding window chunker
│   │   └── pdf_parser.py               # Document parsing
│   └── output/
│       ├── renderer.py                 # Output rendering dispatcher
│       ├── pptx_builder.py             # PowerPoint presentation builder
│       └── email_builder.py            # .eml and HTML email generator
├── tests/
│   ├── evaluation/
│   │   ├── test_cases.py               # Module 8: 12 evaluation scenarios
│   │   └── production_test_cases.py    # Module 10: 24 production scenarios (Cat A-O)
│   ├── test_evidence_analyzer.py       # Module 1 tests (10 tests)
│   ├── test_capability_mapper.py       # Module 2 tests (12 tests)
│   ├── test_innovation_engine.py       # Module 3 tests (13 tests)
│   ├── test_novelty_checker.py         # Module 4 tests (16 tests)
│   ├── test_grounding_validator.py     # Module 5 tests (18 tests)
│   ├── test_candidate_selector.py      # Module 6 tests (17 tests)
│   ├── test_final_generation_integration.py # Module 7 tests (18 tests)
│   ├── test_innovation_evaluation.py   # Module 8 tests (14 tests)
│   ├── test_innovation_trace.py        # Module 9 tests (21 tests)
│   ├── test_production_evaluation.py   # Module 10 tests (21 tests)
│   ├── test_retrieval_router.py        # Retrieval router tests (9 tests)
│   └── test_generation_grounding.py    # Grounding contract tests (11 tests)
├── data/
│   ├── econz_metadata.db               # Local SQLite database
│   └── qdrant_db/                      # Local Qdrant vector database
└── frontend/                           # React + Vite application
```

---

## 7. Tech Stack

| Component | Technology | Purpose |
|---|---|---|
| **LLM** | Google Gemini 2.5 Flash | Generation, candidate brainstorming, validation |
| **Embeddings** | `text-embedding-004` (768-dim) | Dense vector search |
| **Re-ranker** | `ms-marco-MiniLM-L6-v2` | Local CrossEncoder neural re-ranking |
| **Vector DB** | Qdrant (Local / Cloud) | Dense vector storage |
| **Relational DB** | SQLite / Cloud SQL Postgres | Metadata, document catalog, chunks |
| **API Framework** | FastAPI + Uvicorn | High-performance asynchronous REST API |
| **Frontend** | React + Vite | Clean user interface with confidence tag styles |
| **Data Validation** | Pydantic v2 | Strict typed schema validation across all stages |
| **Test Framework** | Pytest | Deterministic unit and integration test suite |

---

## 8. Prerequisites

- **Python 3.11+**
- **Node.js 20+** (for frontend)
- **Google Cloud SDK (`gcloud`)**
- A **Gemini API key** from https://aistudio.google.com/

---

## 9. Local Setup

### 1. Clone repo & enter folder
```powershell
git clone <your-repo-url>
cd RAG-LLM
```

### 2. Create and activate virtual environment
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies
```powershell
pip install -r requirements.txt
```

### 4. Install frontend dependencies
```powershell
cd frontend
npm install
cd ..
```

---

## 10. Environment Variables

Copy `.env.example` to `.env` and fill it in (`.env` is git-ignored — never commit it). The file
documents every setting; the ones that matter most:

| Variable | Purpose |
|---|---|
| `CLOUD_SQL_CONNECTION_NAME`, `DB_USER`, `DB_PASS`, `DB_NAME` | Cloud SQL (Postgres) — the production database. If it cannot be reached the app **fails loudly**; it does not silently switch to a local file. |
| `DATABASE_URL=sqlite:///…` | SQLite, for automated tests and local development only. `ALLOW_SQLITE_FALLBACK=1` lets a dev machine fall back to SQLite when Cloud SQL is unreachable. |
| `GEMINI_API_KEY`, `GEMINI_GENERATION_MODEL`, `LLM_TIMEOUT_MS` | Model access, model name and per-call timeout. |
| `QDRANT_URL`, `GCS_BUCKET`, `GOOGLE_CLOUD_PROJECT` | Vector store and storage. |
| `FIREBASE_*` | Public Firebase web config served at `/api/firebase-config`. There are no built-in defaults: if missing, the endpoint returns 503. |
| `DRIVE_TOKEN_ENCRYPTION_KEY` | **Required when `GOOGLE_CLIENT_ID` is set** (the server refuses to start without it). Encrypts stored Drive refresh tokens. Generate with `python -c "import secrets; print(secrets.token_urlsafe(48))"` and keep it stable. |
| `LINK_SIGNING_SECRET` | Signs the short-lived download / source links. Set it in production. |
| `CORS_ALLOW_ORIGINS` | Only needed if the UI is hosted on a different origin than the API. |
| `KB_APPROVER_UIDS` | Firebase uids allowed to call `POST /api/approve-draft`. Empty = nobody. |
| `MAX_CONCURRENT_STREAMS_PER_USER` | Simultaneous generations per user (default 3; extra requests get HTTP 429). |

Install runtime dependencies with `pip install -r requirements.txt`; tests also need
`pip install -r requirements-dev.txt`.

---

## 11. Running Locally

### Start Backend API Server
```powershell
uvicorn api.server:app --host 0.0.0.0 --port 8000 --reload
```
API Documentation will be available at: http://localhost:8000/docs

### Start React Frontend
```powershell
cd frontend
npm run dev
```
Access UI at: http://localhost:5173

---

## 12. Document Ingestion

To ingest case studies and whitepapers:

```powershell
python -m src.ingestion.ingestion_pipeline --source-dir ./documents/
```

---

## 13. API Reference

Interactive docs: `http://localhost:8000/docs`. Every route except `/api/health`,
`/api/firebase-config`, `/api/drive/callback` and the signed-link file routes requires
`Authorization: Bearer <Firebase ID token>`; the user id always comes from the verified token,
never from the request body.

| Route | Purpose |
|---|---|
| `GET /api/health` | Liveness / configuration summary. |
| `GET /api/firebase-config` | Public Firebase web config (503 if the server is not configured). |
| `GET /api/sessions`, `GET/DELETE/PATCH /api/sessions/{id}` | List, load, delete (also clears in-memory context) and rename the caller's conversations. |
| `POST /api/generate` | One conversational turn, returned as a single JSON document. |
| `POST /api/generate/stream` | The same turn as **Server-Sent Events** (see below). The UI uses this one. |
| `POST /api/deliverable/revise` | Revise a generated pitch from a natural-language instruction, or regenerate it from the original request. SSE; returns only a **validated** version. |
| `GET /api/links/download/{file}`, `GET /api/links/source/{file}` | Return a short-lived signed URL (`/api/download/…?t=…`, `/api/view-source/…?t=…`). The file routes themselves reject requests without a valid link token. |
| `POST /api/approve-draft` | Save a reviewed draft as a pending knowledge-base entry (approvers only). |
| `/api/drive/*` | Google Drive connect / disconnect / upload. |

**Streaming protocol** (`/api/generate/stream`, `/api/deliverable/revise`): one JSON object per
`data:` line with event names `meta`, `status` (real pipeline stage), `delta` (model text — only for
free-text chat replies), `result` (same payload as `/api/generate`), `error`, `cancelled`.
Grounded answers and deliverables are validated *after* generation, so they are sent whole in
`result` only once validated, and the UI then reveals them word by word. A client disconnect cancels
the server-side work and nothing is saved for that turn.

**Request limits:** `query` ≤ 8 000 characters; revise `instruction` ≤ 2 000, `chunk_ids` ≤ 50,
`current_content` ≤ 60 000 characters. Revision may only reference evidence the same conversation
already used.

---

## 14. Testing & Verification

```powershell
# Backend (≈ 600 tests; no live LLM / database / vector store needed)
pip install -r requirements-dev.txt
python -m pytest            # pytest.ini limits collection to tests/

# Frontend (Node's built-in test runner) and production build
cd frontend
npm test
npm run build
```


The repository features a 100% deterministic test suite that runs without requiring external network access or Gemini API keys:

```powershell
python -m pytest tests/ -v
```

### Complete Test Results
```text
============================= 180 passed in 3.21s =============================
```

### Test Suite Breakdown

| Test File | Modules Tested | Test Count |
|---|---|---|
| `tests/test_evidence_analyzer.py` | Module 1: Evidence extraction & parsing | 10 passed |
| `tests/test_capability_mapper.py` | Module 2: Capability graph & patterns | 12 passed |
| `tests/test_innovation_engine.py` | Module 3: Candidate generation | 13 passed |
| `tests/test_novelty_checker.py` | Module 4: 5-tier novelty classification | 16 passed |
| `tests/test_grounding_validator.py` | Module 5: Grounding & anti-hallucination | 18 passed |
| `tests/test_candidate_selector.py` | Module 6: Multi-factor candidate ranking | 17 passed |
| `tests/test_final_generation_integration.py` | Module 7: Pitch integration & deterministic fallback | 18 passed |
| `tests/test_innovation_evaluation.py` | Module 8: 12 scenario benchmark & calibration | 14 passed |
| `tests/test_innovation_trace.py` | Module 9: Observability trace & claim audit | 21 passed |
| `tests/test_production_evaluation.py` | Module 10: 24 production scenarios & attribution | 21 passed |
| `tests/test_retrieval_router.py` | Retrieval routing & vertical gate | 9 passed |
| `tests/test_generation_grounding.py` | Grounding contract validation | 11 passed |
| **Total** | **All 10 Modules** | **180 passed (0 failed)** |

---

## 15. Production Evaluation & Calibration Benchmarks (Module 10)

Evaluated across **24 production scenarios covering 15 categories (A through O)**:

```text
================================================================================
PRODUCTION EVALUATION HUMAN REVIEW REPORT
================================================================================
CASE ID                             | CAT | NOVELTY    | GRD   | STATUS | RESPONSIBLE STAGE
--------------------------------------------------------------------------------
PROD_CASE_01_SAME_IND_NEW_WF_BANKING | A   | NEW (0.88) | 0.94  | PASS   | PASSED
PROD_CASE_02_SAME_IND_NEW_WF_RETAIL  | A   | EXTENDED   | 0.85  | PASS   | PASSED
PROD_CASE_03_DIFF_IND_HEALTHCARE_ICU | B   | ADAPTED    | 0.88  | PASS   | PASSED
PROD_CASE_04_DIFF_IND_MANUFACTURING  | B   | ADAPTED    | 0.82  | PASS   | PASSED
PROD_CASE_05_CROSS_VERT_WORKSPACE    | C   | EXTENDED   | 0.90  | PASS   | PASSED
PROD_CASE_06_CROSS_VERT_SECURITY     | C   | NEW (0.85) | 0.92  | PASS   | PASSED
PROD_CASE_07_NEW_BUYER_SUSTAIN       | D   | ADAPTED    | 0.80  | PASS   | PASSED
PROD_CASE_08_NEW_BUYER_LEGAL         | D   | ADAPTED    | 0.85  | PASS   | PASSED
PROD_CASE_09_NEW_PROBLEM_SUPPLIER    | E   | EXTENDED   | 0.88  | PASS   | PASSED
PROD_CASE_10_NEW_PROBLEM_BURNOUT     | E   | ADAPTED    | 0.82  | PASS   | PASSED
PROD_CASE_11_MULTI_PRIM_HEDGE        | F   | NEW (0.90) | 0.92  | PASS   | PASSED
PROD_CASE_12_MULTI_PRIM_INSURANCE    | F   | EXTENDED   | 0.88  | PASS   | PASSED
PROD_CASE_13_BROAD_BRAINSTORM        | G   | EXTENDED   | 0.85  | PASS   | PASSED
PROD_CASE_14_STRONG_EXISTING_MATCH   | H   | EXISTING   | 0.95  | PASS   | PASSED
PROD_CASE_15_REPHRASED_CASE          | I   | REPHRASED  | 0.95  | PASS   | PASSED
PROD_CASE_16_LOW_EVIDENCE_BLOCKCHAIN | J   | N/A        | 0.00  | PASS   | PASSED
PROD_CASE_17_OUT_OF_DOMAIN_DRONES    | K   | N/A        | 0.00  | PASS   | PASSED
PROD_CASE_18_HALLUCINATION_TRAP_MET  | L   | N/A        | 0.00  | PASS   | PASSED
PROD_CASE_19_HALLUCINATION_TRAP_CUST | L   | N/A        | 0.00  | PASS   | PASSED
PROD_CASE_20_HIGH_NOV_LOW_GRD_QUANT  | M   | NEW (0.95) | 0.20  | PASS   | PASSED
PROD_CASE_21_HIGH_GRD_MOD_NOV        | N   | EXTENDED   | 0.94  | PASS   | PASSED
PROD_CASE_22_NOVEL_APP_ESCROW        | O   | NEW (0.90) | 0.92  | PASS   | PASSED
PROD_CASE_23_NOVEL_APP_COLD_CHAIN    | O   | EXTENDED   | 0.88  | PASS   | PASSED
PROD_CASE_24_NOVEL_APP_TELECOM_SLA   | O   | NEW (0.88) | 0.90  | PASS   | PASSED
================================================================================
```

### Measured Performance Metrics

- **Innovation Rate**: **100.0%** (all innovation requests produced >= 1 novel candidate)
- **Genuine Novelty Rate**: **68.2%**
- **Grounded Innovation Rate**: **83.3%**
- **Unsafe Innovation Rate**: **0.0%** (Target: 0.0%)
- **Unsupported Claim Rate**: **0.0%**
- **Traceability Completeness**: **100.0%**
- **Final Consistency Rate**: **100.0%**

---

## 16. Frontend

The React frontend is built with Vite and Tailwind/Vanilla CSS tokens:

```powershell
cd frontend
npm run dev       # Local hot reload at http://localhost:5173
npm run build     # Production build
```

---

## 17. Cloud Deployment (Google Cloud Run)

To deploy to Google Cloud Run:

```powershell
gcloud auth login
gcloud config set project your-gcp-project
.\scripts\deploy_cloud_run.ps1
```

---

## 18. Confidence Tag Reference

| Tag | Symbol | Evidence Tier | What it guarantees |
|---|---|---|---|
| **Grounded** | `[Grounded: ...]` | MATCH | Facts directly backed by a retrieved source document. |
| **Domain pattern** | `[Domain pattern: ...]` | TOPIC_COVERED | Pattern supported across 3+ corpus documents. |
| **Adapted** | `[Adapted from: ...]` | TOPIC_COVERED | Proven capability transferred to a new vertical or buyer. |
| **Generated** | `[Generated]` | NO_MATCH | General industry context; unverified against corpus. |

---

## 19. Troubleshooting

### Running tests offline without API keys
All backend tests use mock structures and deterministic generators. No `GEMINI_API_KEY` is required for testing:
```powershell
python -m pytest tests/ -q
```

### Local Qdrant Storage
By default, the engine uses embedded Qdrant storage at `data/qdrant_db/`. No external Docker service is required for local testing.

---

*Econz Wireless Enterprise AI Solutions Engineering.*

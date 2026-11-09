
# Econz Grounded RAG Pitch Engine — Architecture & Ideas

## What You're Actually Building

A **Grounded Sales Intelligence Engine** that:
1. Ingests live data (company profiles, industry use cases, email templates) via web scraping
2. Stores it in a hybrid vector + relational store
3. At query time, retrieves the most relevant grounded context
4. Generates a **pitch deck outline**, **one-slide summary**, or **ready-to-send email** — with citations, so every claim is traceable to a source

The anti-hallucination guarantee comes from **grounding every generation step** to retrieved chunks. Nothing is invented — if it's not in the retrieval, it's not in the output.

---

## Core Architecture — Three Layers

```
┌─────────────────────────────────────────────────────────┐
│  LAYER 1 — DATA INGESTION (offline / scheduled)         │
│                                                         │
│  Web Scraper ──► Chunker ──► Embedder ──► Qdrant        │
│                         └──► Postgres (metadata/raw)    │
└─────────────────────────────────────────────────────────┘
              │
              ▼
┌─────────────────────────────────────────────────────────┐
│  LAYER 2 — RETRIEVAL (at query time)                    │
│                                                         │
│  User Scenario ──► Query Embedding                      │
│                        ├──► Qdrant (semantic search)    │
│                        └──► Postgres (keyword/metadata) │
│                                ▼                        │
│                         Ranked Context Chunks           │
└─────────────────────────────────────────────────────────┘
              │
              ▼
┌─────────────────────────────────────────────────────────┐
│  LAYER 3 — GENERATION (LangGraph orchestration)         │
│                                                         │
│  Context + Schema ──► Gemini (structured JSON out)      │
│                           ├──► Pitch Deck (PPTX/PDF)   │
│                           ├──► One-Slide Summary        │
│                           └──► Email (compose + send)   │
└─────────────────────────────────────────────────────────┘
```

---

## Data Sources (What You Scrape)

| Source Type | What to Scrape | Where to Get It |
|---|---|---|
| **Company profiles** | Name, size, industry, recent news, pain points | LinkedIn, company websites, Crunchbase |
| **Industry use cases** | Real deployments of your product/solution | G2, Gartner, vendor case study pages |
| **Email templates** | High-conversion outreach patterns | Your own archive + public sales blogs |
| **Recent news** | Earnings, layoffs, product launches, funding | Google News RSS, NewsAPI, SEC filings |
| **Pitch context** | Competitor moves, market trends | Industry reports, press releases |

> **Anti-hallucination rule**: Every scraped chunk gets a `source_url + scraped_at` timestamp stored in Postgres. Generation is always conditioned on retrieved chunks, never on model memory.

---

## Tech Stack — Full Breakdown

### Ingestion
| Component | Tool | Why |
|---|---|---|
| Web scraping | `playwright` + `beautifulsoup4` | JS-heavy sites need Playwright; BS4 for static |
| HTML → clean text | `trafilatura` | Better than raw BS4 for article extraction |
| Chunking | `langchain` text splitters | Proven, configurable overlap |
| Embedding | `text-embedding-004` (Google) | Free on Gemini API, 768-dim, strong quality |
| Vector store | **Qdrant** (already set up) | Fast ANN, rich metadata filtering |
| Metadata store | **Postgres** (already set up) | Source URLs, timestamps, chunk lineage |
| Job scheduler | `APScheduler` or `celery` | Refresh scraped data on a schedule |

### Retrieval
| Component | Tool | Why |
|---|---|---|
| Hybrid search | Qdrant (dense) + Postgres full-text | Best of semantic + keyword |
| Re-ranking | `cross-encoder/ms-marco-MiniLM` (HuggingFace) | Cheap local re-ranker, big accuracy boost |
| Context window packing | LangChain `ContextualCompressionRetriever` | Fits more relevant chunks in the prompt |

### Generation & Orchestration
| Component | Tool | Why |
|---|---|---|
| LLM | **Gemini 1.5 Flash / Pro** | You already have the key; structured output proven in Phase 0 |
| Structured output | `response_schema` (already proven) | Guarantees JSON — no parsing hacks |
| Orchestration | **LangGraph** | Stateful multi-step: retrieve → draft → validate → output |
| Prompt management | LangChain prompt templates | Versioned, testable |

### Output Rendering
| Output | Tool | Notes |
|---|---|---|
| Pitch deck (PPTX) | `python-pptx` | Programmatic slide generation from JSON |
| PDF export | `WeasyPrint` or `reportlab` | HTML → PDF for pitch deck |
| One-slide summary | `python-pptx` | Single slide, same pipeline |
| Email compose | `jinja2` template + SMTP | Template filling from generated JSON |
| Email send | `smtplib` or `SendGrid API` | SendGrid gives delivery tracking |

### API / Interface
| Component | Tool | Why |
|---|---|---|
| Backend API | **FastAPI** | Async, auto-docs, easy to extend |
| Frontend (optional) | Simple HTML + JS | Keep it light for now |
| Auth | API key header | Simple for internal/demo use |

---

## LangGraph Flow — The Intelligence Loop

```
START
  │
  ▼
[Node 1] parse_scenario
  Parse user input → extract: company name, industry, intent (pitch/email/slide)
  │
  ▼
[Node 2] retrieve_context
  Embed query → Qdrant semantic search + Postgres metadata filter
  Re-rank top-k chunks
  │
  ▼
[Node 3] validate_grounding
  Check: do we have enough context? (< threshold → flag "low confidence")
  │
  ├── (sufficient) ──►
  │
[Node 4] generate_structured_output
  Gemini call with response_schema:
    - pitch_deck_outline  (list of slides with bullet points + sources)
    - one_slide_summary   (title, 3 bullets, CTA)
    - email_draft         (subject, body, personalization tokens)
  │
  ▼
[Node 5] render_output
  python-pptx → PPTX file
  jinja2      → HTML email
  │
  ▼
[Node 6] (conditional) send_email
  Only fires if user explicitly confirms
  │
  ▼
END — return artifact paths + source citations
```

---

## Anti-Hallucination Strategy (Grounding Mechanism)

This is the most important part. Three enforced layers:

1. **Source-locked retrieval** — Every prompt includes retrieved chunks with their `source_url`. The system prompt says: *"Only use information from the provided context. If the context does not contain enough information, say so."*

2. **Structured output schema** — Gemini returns JSON with a `citations` array. Each generated claim maps to a chunk ID, which maps to a source URL stored in Postgres. If a field has no citation, the validator node flags it.

3. **Confidence scoring** — Each output block gets a `confidence` score (0–1) based on retrieval similarity scores. Low-confidence blocks are highlighted in the output, not silently dropped.

---

## Phase-by-Phase Build Plan (After Phase 0)

| Phase | Goal | Key Deliverable |
|---|---|---|
| **Phase 0** ✅ | Prove all dependencies work | 4 check scripts passing |
| **Phase 1** | Data ingestion pipeline | Scraper → Qdrant + Postgres populated |
| **Phase 2** | Retrieval layer | Hybrid search returning ranked chunks |
| **Phase 3** | LangGraph orchestration | Multi-node graph producing JSON |
| **Phase 4** | Output rendering | PPTX + email generation |
| **Phase 5** | Email send + FastAPI | End-to-end API with send capability |
| **Phase 6** | Evaluation | RAGAS metrics, hallucination audit |

---

## Evaluation Scope (What You're Being Graded On)

Based on your description, your evaluation likely covers:

| Criterion | How This Design Addresses It |
|---|---|
| **Groundedness / No hallucination** | Source-locked prompts + citation JSON + confidence scores |
| **RAG architecture** | Proper ingest → chunk → embed → retrieve → generate loop |
| **Multi-output types** | Pitch deck, one-slide, email — same pipeline, different schemas |
| **Live/recent data** | Scraper refreshes on schedule; `scraped_at` timestamp in every chunk |
| **Industry coverage** | Metadata filters by industry in Qdrant |
| **Email send** | Conditional node in LangGraph, SMTP/SendGrid |
| **Code quality** | LangGraph nodes are pure functions; easy to test individually |

> [!IMPORTANT]
> **What NOT to build for the evaluation** — avoid scope creep:
> - No user auth system beyond an API key
> - No complex frontend — a simple form or CLI is enough to demo
> - No fine-tuning — RAG is the mechanism, not LoRA/PEFT
> - No real-time streaming (nice-to-have, not core)

---

## Minimum Viable Demo Flow

```
User types:
  "Generate a pitch for Acme Corp (fintech, Series B) around our fraud detection solution"

System:
  1. Scrapes / retrieves: Acme Corp recent news, fintech fraud use cases, email templates
  2. Generates JSON: { pitch_outline: [...], email_draft: {...}, confidence: 0.87, citations: [...] }
  3. Renders: acme_corp_pitch.pptx + acme_corp_email.html
  4. Prints: "[PASS] Pitch generated. Sources: 7 chunks. Confidence: 0.87"
  5. Asks: "Send email to [address]? (y/n)"
```

This is a **complete, demonstrable loop** that hits every requirement you described.

---

## Recommended First Step After Phase 0

Build the **ingestion pipeline** (Phase 1):
- Pick 2–3 URLs to scrape (a company page, an industry use case page, one email template)
- Run them through Playwright → trafilatura → chunker → embedder → Qdrant
- Confirm chunks land in Qdrant with correct metadata in Postgres

That gives you real data to test retrieval against in Phase 2 — no mocked data, no guessing.


Econz Grounded RAG Pitch & Innovation Engine — Web Application Summary
The Econz Grounded RAG Pitch & Innovation Assistant is an enterprise sales intelligence and autonomous innovation application. It prevents hallucinations by grounding every sales pitch, executive slide summary, email draft, and novel business solution to verified case study documents and technical primitives stored in a hybrid vector database and Google Cloud Storage.

1. Core Functionalities
1.1 Multi-Mode Intent & Query Routing
The system dynamically classifies incoming queries into specific execution pathways:

GENERATE: Generates source-backed pitch briefs, executive one-slide summaries, and personalized outreach emails.
SYNTHESIS: Autonomous innovation reasoning that combines verified technical building blocks across verticals to invent novel workflows without hallucinating fake certifications, clients, or metrics.
CONSULT: Grounded conversational advisory acting as an AI solution architect with inline document citations.
BROWSE / CLARIFY: Scopes available case studies across Fintech, Cloud, AI/GenAI, and Google Workspace.
CHITCHAT: Zero-retrieval conversational responses for quick greetings or system capability inquiries.
1.2 Three-Tier Confidence & Hard Vertical Gating
Every generation request passes through a Retrieval Router that enforces epistemic integrity:

Tier 1 (MATCH): Direct vertical & topic match. Uses source facts, client outcomes, and inline tags ([Grounded: DOC_ID]).
Tier 2 (TOPIC_COVERED): Topic exists in other verticals or partial corpus coverage. Generates an adapted solution tagged ([Adapted from: DOC_ID (source_vertical) -> TARGET_VERTICAL]).
Tier 3 (NO_MATCH): Out-of-domain topic. Employs qualitative domain reasoning without inventing metrics, tagged ([Generated]).
1.3 The Grounded Innovation Engine (Modules 1–10)
For cross-domain problem solving, the system runs an autonomous ideation pipeline:

Structured Evidence Analyzer: Extracts atomic capabilities, mechanisms, and proof points from retrieved chunks.
Capability & Pattern Mapper: Connects capabilities into cross-source relationship graphs.
Innovation Candidate Generator: Synthesizes 5–10 candidate ideas applying verified capabilities to new target verticals.
5-Tier Novelty Checker: Classifies candidates (EXISTING, REPHRASED, ADAPTED, EXTENDED, NEW) to prevent superficial case-study copying.
Grounding & Anti-Hallucination Validator: Validates that all technical primitives are verified; blocks fabricated ROI, fake clients, or ungrounded claims.
Composite Candidate Selector: Ranks candidates using a 6-factor composite score to pick 1 Primary Idea + up to 2 Diverse Alternatives.
Observable Innovation Trace: Emits a programmatic audit trace (InnovationTrace) of every evaluated claim.
1.4 Multi-Deliverable Export & In-Memory Editing
Executive Summary Card & Live Editor: Interactive in-place editing of generated summary titles and problem/solution/proof-point sections in the UI.
PowerPoint Presentation (.pptx): Automated slide deck generation via server-side python-pptx (stored in GCS) and browser-based client export using pptxgenjs.
Cold Outreach Email: Generates personalized subject lines, pain point narratives, and call-to-actions.
PDF Source Viewer: Instant inline access to original case study PDFs via short-lived GCS signed URLs.
Feedback Loop (approve-draft): Allows users to approve fallback drafts to save them as pending knowledge-base entries in Cloud SQL.
2. Application Architecture & Routes
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                                FRONTEND (React + Vite SPA)                             │
│  [Sidebar]                  [Thread & Turn Cards]                  [Context Panel]     │
│  - Session History          - Markdown Pitch Briefs                - Grounded Evidence │
│  - New Chat / Rename / Del  - Interactive Summary Card & PPTX      - GCS Source PDFs   │
│  - Google Auth Gate         - Outreach Email Draft                 - Innovation Traces │
└───────────────────────────────────────────┬────────────────────────────────────────────┘
                                            │ HTTP / JSON (REST API)
                                            ▼
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                                BACKEND (FastAPI API Server)                            │
│  [api/server.py]                                                                       │
│  ├── /api/generate            ──► [pipeline.py] Orchestrator                          │
│  ├── /api/sessions/*          ──► [chat_store.py] Cloud SQL / SQLite Session Store     │
│  ├── /api/view-source/*       ──► [gcs_storage.py] 15-min GCS Signed URL Redirect     │
│  ├── /api/download/*          ──► [gcs_storage.py] Attachment Download Redirect        │
│  └── /api/approve-draft       ──► [db.py] Feedback Loop to Ingested Docs Table         │
└───────────────────────┬───────────────────────────┬────────────────────────────────────┘
                        │                           │
        ┌───────────────┴───────────────┐   ┌───────┴────────────────────────────┐
        ▼                               ▼   ▼                                    ▼
┌──────────────────────────────┐ ┌───────────────────────────┐ ┌─────────────────────────┐
│       AI & RETRIEVAL         │ │         STORAGE           │ │       EXTERNAL GCP      │
│ - Qdrant (Dense Vectors)     │ │ - Cloud SQL (PostgreSQL)  │ │ - GCS Source PDFs       │
│ - CrossEncoder (Reranker)    │ │   / Local SQLite          │ │ - GCS Generated Decks   │
│ - Gemini 2.5 Flash           │ │   (sessions & messages)   │ │ - Firebase Auth         │
│ - text-embedding-004         │ │                           │ │                         │
└──────────────────────────────┘ └───────────────────────────┘ └─────────────────────────┘
2.1 Backend API Routes (

api/server.py
)
Method	Endpoint	Description
POST	/api/generate	Main RAG pipeline entrypoint. Runs classification, hybrid retrieval, grounding validation, Gemini generation, PPTX rendering, and saves turn to DB.
GET	/api/sessions	Lists all conversation sessions with turn counts and timestamps.
GET	/api/sessions/{session_id}	Retrieves full turn history for a given conversation.
DELETE	/api/sessions/{session_id}	Deletes a conversation session and cascades message history.
PATCH / PUT / POST	/api/sessions/{session_id} (/rename)	Renames a conversation session title.
GET	/api/view-source/{filename}	Generates a 15-minute GCS signed URL (302 redirect) to view the raw source PDF inline.
GET	/api/download/{filename}	Generates a short-lived signed URL (302 redirect) forcing attachment download of .pptx decks.
POST	/api/approve-draft	Saves an approved TOPIC_COVERED / NO_MATCH draft into the database as a pending knowledge-base entry.
GET	/api/firebase-config	Exposes client Firebase configuration dynamically from environment variables.
GET	/api/health	Health check endpoint returning backend, Gemini, GCS bucket, and Database status.
GET	/api/debug-sources	Diagnostic endpoint listing all indexed PDFs across GCS industry prefixes.
GET	/ / /*	Serves the compiled React Vite Single Page Application (SPA) static bundle.
2.2 Frontend UI Structure (

frontend/src
)


App.jsx
: Main state controller for active sessions, user authentication, streaming turn states, and layout toggles.


AuthGate.jsx
: Firebase Google OAuth login screen.


Sidebar.jsx
: Left-side navigation for conversation management (New Chat, Session list, Inline rename, Delete, and User Logout).


TopBar.jsx
: Header containing conversation title, sidebar toggle, and Evidence Panel toggle button.


Turn.jsx
: Renders individual message turns, orchestrating specific deliverable cards:


SummaryCard.jsx
: Executive summary with view and inline edit mode.


DeckCards.jsx
: Slide breakdown cards with direct PPTX download triggers.


EmailCard.jsx
: Formatted cold outreach email draft.


FallbackPitchCard.jsx
: Displays TOPIC_COVERED and NO_MATCH banners with "Approve & Save" feedback button.


CompanyContextCard.jsx
: Displays user-supplied or AI-enriched prospect intel.


ContextPanel.jsx
: Collapsible right-hand drawer detailing matched documents, relevance scores, and direct view-source links.


Composer.jsx
: Prompt input box with multiline auto-expand and submit handlers.
3. End-to-End Communication Flow
The lifecycle of a single user request flows through the components as follows:

mermaid
sequenceDiagram
    autonumber
    actor User
    participant UI as React Frontend (App.jsx)
    participant API as FastAPI (server.py)
    participant DB as PostgreSQL (Cloud SQL)
    participant Pipe as Pipeline Orchestrator
    participant Ret as Retriever & Qdrant & CrossEncoder
    participant LLM as Google Gemini 2.5 Flash
    participant GCS as Google Cloud Storage
    User->>UI: Types query (e.g., "AI Fraud detection pitch for Series B fintech")
    UI->>API: POST /api/generate { query, session_id, history }
    API->>DB: create_or_get_conversation() & fetch prior turns
    API->>Pipe: run_pipeline(user_query, history)
    
    rect rgb(240, 248, 255)
        note right of Pipe: Pipeline Execution & Concurrency
        Pipe->>Pipe: classify_intent_full() (Intent = GENERATE / SYNTHESIS / etc.)
        par Concurrent Retrieval & Enrichment
            Pipe->>Ret: Dense Vector Search (Qdrant) + Metadata Filter + CrossEncoder Rerank
            Pipe->>Ret: Topic Cluster Retrieval (Cluster count)
            Pipe->>LLM: Optional Web / Prospect Enrichment (Gemini)
        end
        Pipe->>Pipe: route_retrieval_verdict() (MATCH / TOPIC_COVERED / NO_MATCH)
        opt Intent is SYNTHESIS
            Pipe->>Pipe: Run Modules 1-6 (Evidence Analyzer -> Novelty Checker -> Grounding Validator -> Candidate Selector)
        end
        Pipe->>LLM: generate(structured_prompt) with response_schema
        LLM-->>Pipe: Return Grounded Structured JSON Output
    end
    opt PPTX Requested
        Pipe->>API: render(format="pptx")
        API->>GCS: Upload .pptx to gs://econz-rag-assets/outputs/pptx/
    end
    API->>DB: save_message_turn() (persists turn, sources, response_json)
    API-->>UI: Return JSON { response, related_files, sources, retrieval_verdict, pptx_url }
    UI-->>User: Render Turn Cards, Executive Summary, Email Draft & Evidence Drawer
Detailed Step-by-Step Breakdown
User Interaction & Client Dispatch:
User submits a prompt in 

Composer.jsx
.


App.jsx
 adds an optimistic loading turn to the UI thread and invokes generatePitch() from 

src/lib/api.js
.
Session Context Resolution:


api/server.py
 receives POST /api/generate.
It initializes or verifies the session_id and loads the last 6 turns from PostgreSQL / SQLite via 

chat_store.py
.
Intent Classification:


pipeline.py
 invokes 

classifier.py
 (classify_intent_full) to extract the intent type, deliverable flags (include_email, include_deck), and target prospect information.
Concurrent Hybrid Retrieval & Enrichment:
Chunks are fetched via 

capability_retriever.py
 / 

retriever.py
 using Qdrant (dense 768-dim embeddings via text-embedding-004) and re-ranked using the local ms-marco-MiniLM-L6-v2 cross-encoder.
Concurrently, a thread pool pulls broader topic clusters and extracts public facts about the prospect using Gemini Flash.
Retrieval Routing & Innovation Reasoning:


retrieval_router.py
 evaluates candidate chunks against the target vertical.
If SYNTHESIS is active, 

evidence_analyzer.py
, 

capability_mapper.py
, 

innovation_engine.py
, 

novelty_checker.py
, 

grounding_validator.py
, and 

candidate_selector.py
 assemble and validate the optimal pitch candidate.
Structured LLM Generation:


generator.py
 calls gemini-2.5-flash with strict system instructions and Pydantic-grounded JSON schemas, guaranteeing anti-hallucinated citations ([DOC-ID]).
Artifact Rendering & Cloud Upload:
If slide deliverables are requested, 

renderer.py
 generates the .pptx file via python-pptx and 

gcs_storage.py
 uploads it to gs://econz-rag-assets/outputs/pptx/.
State Persistence:


chat_store.py
 commits the turn, JSON response, citation references, and source metadata into Cloud SQL.
UI Delivery & Evidence Exploration:
The API returns the payload to React.


Turn.jsx
 displays the pitch cards. Clicking on any citation or PDF badge fires /api/view-source/{filename} to inspect the original PDF directly in a new browser tab.
4. Key Technologies & Storage Components
Frontend: React 18, Vite, Vanilla CSS design system, Lucide icons, PPTXGenJS (client export), Firebase Auth SDK.
Backend API: FastAPI, Pydantic v2, Uvicorn, Python-dotenv.
LLM & Embeddings: Google GenAI SDK (gemini-2.5-flash, text-embedding-004).
Vector & Semantic Search: Qdrant Vector DB, HuggingFace Sentence-Transformers (ms-marco-MiniLM-L6-v2).
Relational Storage: PostgreSQL (Google Cloud SQL) in production / SQLite for local development (conversations, messages, ingested_documents, crawled_pages).
Cloud Storage: Google Cloud Storage (econz-rag-assets bucket) for raw source case study PDFs and exported .pptx decks with 15-minute signed URL access.
# Hallucination-Aware Healthcare Information Assistant

An AI-powered healthcare information assistant combining Generative AI, Retrieval-Augmented Generation (RAG), medical safety checks, and lung CT scan analysis in a unified web application.

The project aims to make general healthcare information easier to understand while helping users identify warning signs and understand when professional medical attention may be necessary.

> **Disclaimer:** This is an academic prototype, not a medical device or a substitute for professional medical advice. Its scan-classification component currently uses a synthetic demonstration model and must not be used for clinical decisions.

## Overview

The Healthcare Information Assistant combines two main capabilities:

1. **Healthcare Chat Assistant** – Uses Google's Gemini API to answer healthcare questions, provide general patient guidance, and retrieve relevant medical information through RAG.
2. **Lung CT Scan Analysis** – Provides a demonstration workflow for classifying lung CT images into Normal, Benign, and Malignant categories.

The system also incorporates emergency triage, response validation, and grounding checks intended to reduce unsupported medical claims.

## Key Features

### 1. AI Healthcare Chatbot
- Natural-language healthcare question answering.
- General explanations of medical conditions, symptoms, and medical terminology.
- Basic, low-risk patient guidance and health education.
- Follow-up guidance and warning-sign awareness.
- Gemini-powered response generation.

### 2. Retrieval-Augmented Generation (RAG)
- Retrieval of relevant medical reference information.
- Supabase PostgreSQL and pgvector integration.
- Embedding-based document retrieval.
- Medical source information associated with retrieved content.
- Grounding verification for answers generated using retrieved references.
- Abstention when an answer cannot be adequately supported by available references.

### 3. Hallucination and Safety Checks
- Structured response parsing and validation.
- Emergency triage before AI response generation.
- Medical response safety checks.
- Evidence-aware response verification.
- Explicit disclosure when general answers have not been verified against the application's reference library.

### 4. Lung CT Scan Classification
- Demonstration classification categories:
  - Normal
  - Benign
  - Malignant
- Confidence-related model output.
- Intended support for visual explanation and scan-history workflows.

**Important:** The currently configured scan model is a synthetic demonstration model, not a validated model trained on real patient CT data. Its predictions and confidence values are not clinically meaningful.

### 5. User Authentication and Database
- Supabase authentication.
- PostgreSQL database integration.
- Supabase Storage integration.
- Backend-protected application routes.

## Technology Stack

| Component | Technology |
|---|---|
| Frontend | React.js |
| Development server | Vite |
| Backend | Python, Flask |
| AI model/API | Google Gemini API |
| Retrieval-Augmented Generation | RAG |
| Embeddings | Google Generative AI Embeddings |
| Vector database | PostgreSQL with pgvector |
| Authentication | Supabase Auth |
| Database | Supabase |
| Image processing | Python, Pillow / relevant imaging libraries |
| ML framework | PyTorch / Torchvision |
| Programming languages | Python, JavaScript |

## System Architecture

```text
                 USER
                   |
                   v
            REACT FRONTEND
                   |
                   v
             FLASK BACKEND
                   |
          +--------+---------+
          |                  |
          v                  v
     EMERGENCY TRIAGE    USER AUTHENTICATION
          |                  |
          v                  v
     CHAT PROCESSING      SUPABASE
          |
          v
     MEDICAL RAG RETRIEVAL
          |
          v
     SUPABASE + PGVECTOR
          |
          v
      GEMINI RESPONSE
          |
          v
    RESPONSE VALIDATION
          |
          v
    GROUNDING VERIFICATION
          |
          v
       FINAL ANSWER
```

The CT scan demonstration workflow is a separate processing path from the healthcare chatbot.

## CT Scan Modelling and Trust Layer

The repository also contains a separate experimental modelling pipeline under `src/`. Its purpose is to investigate selective classification and model reliability rather than claim clinically validated lung cancer detection.

The experimental approach consists of:

1. **Classifier probe:** A classifier trained on frozen pretrained image features (Model 1).
2. **Trust Layer:** A model designed to estimate when Model 1 may be incorrect (Model 2).
3. **Conformal abstention:** A selective prediction mechanism intended to provide a statistical coverage guarantee under its required assumptions.

The central evaluation concept is the **risk–coverage curve**: how accurate the system is on the cases it chooses to answer, and how often it answers.

### Modelling Pipeline

#### 1. Install dependencies

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
```

PyTorch is the main heavy dependency required by `src/features.py`. Other pipeline components may run without it.

#### 2. Run the synthetic self-test

```bash
python -m src.selftest
```

This runs the pipeline on synthetic data and checks the split, model, trust, and figure-generation stages.

#### 3. Build the dataset manifest

Example commands:

```bash
python -m src.manifest --root data/ct --modality ct --out manifests/ct.csv --source lidc

python -m src.manifest --root data/cxr --modality cxr --out manifests/cxr.csv --source iqoth
```

If labels are stored in a spreadsheet:

```bash
python -m src.manifest --root data/ct --modality ct --labels data/ct_labels.csv --out manifests/ct.csv
```

Expected CSV columns:

```text
path,label
```

An optional `patient_id` column can also be supplied.

#### 4. Split by patient

```bash
python -m src.splits --manifest manifests/ct.csv --out manifests/ct_split.csv
```

The split uses patient-level grouping rather than splitting individual image files randomly. This helps prevent data leakage when multiple images belong to the same patient.

#### 5. Extract image features

```bash
python -m src.features --manifest manifests/ct_split.csv --root . --out cache/ct
```

The feature extraction pipeline uses pretrained representations and caches the extracted features.

#### 6. Train the classifier and Trust Layer

```bash
python -m src.model --cache cache/ct --out runs/ct_head

python -m src.trust --cache cache/ct --model runs/ct_head --out runs/ct_trust

python -m src.figures --cache cache/ct --model runs/ct_head --trust runs/ct_trust --out reports/ct
```

### Evaluation Outputs

The reporting pipeline can generate:

| Output | Purpose |
|---|---|
| `risk_coverage.png` | Evaluates selective prediction performance |
| `calibration.png` | Examines probability calibration |
| `confusion.png` | Displays classification error patterns |
| `summary.md` | Summarises evaluation results |

### Important Modelling Considerations

- Patient-level splitting is important to reduce data leakage.
- CT volumes may be represented through selected axial slices, depending on the preprocessing pipeline.
- A classifier trained on frozen features should not be described as a fine-tuned CNN.
- The Trust Layer and conformal abstention require appropriate independent evaluation.
- Any reported performance must come from actual experiments on appropriately separated data.
- A high accuracy score alone does not establish clinical usefulness.

**Current status:** This modelling pipeline is separate from the deployed healthcare chatbot. Its experimental results must not be presented as validated clinical performance.

## Project Structure

```text
Healthcare-Assistant-AI/
│
├── .vscode/
│   └── tasks.json
│
├── backend/
│   ├── app/
│   │   ├── routes.py
│   │   └── services/
│   │       ├── chat.py
│   │       ├── grounding.py
│   │       ├── model.py
│   │       ├── rag.py
│   │       └── triage.py
│   ├── sql/
│   └── tests/
│
├── frontend/
│   ├── src/
│   ├── package.json
│   └── vite.config.js
│
├── docs/
├── models/
├── src/
├── dev.py
├── requirements.txt
├── package.json
└── README.md
```

## Requirements

- Python 3.12
- Node.js and npm
- Supabase project
- Google Gemini API key
- Git

## Local Installation

### 1. Clone the repository

```bash
git clone https://github.com/swarnava-stack/Healthcare-Assistant-AI.git
cd Healthcare-Assistant-AI
```

### 2. Create a Python virtual environment

```powershell
py -3.12 -m venv .venv
```

Activate it in Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install Python dependencies

```powershell
pip install -r requirements.txt
```

### 4. Install frontend dependencies

```powershell
cd frontend
npm install
cd ..
```

### 5. Configure environment variables

Create the required environment files using the project's existing configuration.

Backend environment variables include:

```env
SUPABASE_URL=YOUR_SUPABASE_URL
SUPABASE_ANON_KEY=YOUR_SUPABASE_PUBLISHABLE_KEY
SUPABASE_SERVICE_ROLE_KEY=YOUR_SUPABASE_SECRET_KEY
GEMINI_API_KEY=YOUR_GEMINI_API_KEY
GEMINI_MODEL=YOUR_CONFIGURED_GEMINI_MODEL
```

Frontend environment variables include:

```env
VITE_API_BASE=/api
VITE_SUPABASE_URL=YOUR_SUPABASE_URL
VITE_SUPABASE_ANON_KEY=YOUR_SUPABASE_PUBLISHABLE_KEY
```

**Never commit actual API keys, database passwords, or secret keys to GitHub.**

### 6. Start the application

From the project root:

```powershell
.\.venv\Scripts\python.exe .\dev.py
```

The development launcher starts the Flask backend and React frontend and opens the application in the browser.

Frontend:

```text
http://127.0.0.1:5173
```

Backend health endpoint:

```text
http://127.0.0.1:5000/api/health
```

## Environment and Security

- Keep `.env` files private.
- Do not expose Supabase secret keys in frontend code.
- Keep service-role credentials on the backend only.
- Use appropriate database Row Level Security policies.
- Do not upload private patient information or medical records to a public repository.

## Current Limitations

- The CT scan classifier is currently a synthetic demonstration model and is not clinically validated.
- General chatbot responses without retrieved references are not verified against the application's medical reference library.
- RAG answer quality depends on the availability and quality of ingested medical reference documents.
- The system is an academic prototype and has not been approved for clinical use.

## Future Improvements

- Integrate a properly trained and independently evaluated lung CT classification model.
- Expand the verified medical knowledge base.
- Improve retrieval relevance and evidence coverage.
- Strengthen medical safety evaluation and emergency triage.
- Improve response latency and conversational context handling.
- Add more comprehensive patient-history and scan-management workflows.
- Evaluate hallucination detection using a curated medical question-answer benchmark.

## Academic Project

Developed as a Bachelor of Technology Computer Science and Engineering project.

**Project focus:** Generative AI, Retrieval-Augmented Generation, Healthcare Information Systems, Hallucination Detection, and Medical Image Analysis.

---

**Disclaimer:** This software is intended for educational and research purposes only. It must not be used to diagnose, treat, or make clinical decisions about any person.
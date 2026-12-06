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

## Project Structure

```text
Healthcare-Information-Assistant/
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
│   │       └── rag.py
│   ├── sql/
│   └── .env
│
├── frontend/
│   ├── src/
│   ├── package.json
│   └── .env
│
├── docs/
├── src/
├── dev.py
├── requirements.txt
└── README.md
```

*The structure above is representative; additional files may exist in the actual project.*

## Requirements

- Python 3.12
- Node.js and npm
- Supabase project
- Google Gemini API key
- Git

## Local Installation

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd YOUR_PROJECT_FOLDER
```

### 2. Create a Python virtual environment

```bash
py -3.12 -m venv .venv
```

Activate it in Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 4. Install frontend dependencies

```bash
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

```bash
python dev.py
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

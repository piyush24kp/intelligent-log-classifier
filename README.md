# Text Classification using Regex + Statistical ML + LLM

Project 5 from the [codebasics.io](https://codebasics.io) "5 AI Projects That Will Matter in 2026" series.

A **hybrid log classifier** that cascades through three tiers to classify programming logs into one of three categories: **Security Alert**, **Resource Usage**, or **Workflow Error**.

---

## How It Works

```
Input Log Message
       │
       ▼
┌─────────────────┐
│ Regex Classifier │  ──── match ────► Return label (confidence: 100%)
└─────────────────┘
       │ no match
       ▼
┌──────────────────────────────────┐
│ ML Classifier                    │  ──── confidence ≥ 75% ────► Return label
│ (sentence-transformers + LR)     │
└──────────────────────────────────┘
       │ low confidence
       ▼
┌──────────────────────────────────┐
│ LLM Classifier                   │  ──── always returns ────► Return label
│ (Groq Llama-3.3-70b, few-shot)   │
└──────────────────────────────────┘
```

**Why this design?**
- Regex is instant and 100% deterministic for logs with fixed structure
- ML handles variable patterns efficiently without API calls
- LLM is the safety net for anything novel or ambiguous

---

## Log Categories

| Category | Example |
|---|---|
| **Security Alert** | `Multiple login failures occurred on user 9052 account` |
| **Resource Usage** | `[instance: bf8a4] Total memory: 64172 MB, used: 512 MB phys_disk=15GB` |
| **Workflow Error** | `Escalation rule execution failed for ticket ID 9807 - undefined escalation level` |

---

## Project Structure

```
Text Classification/
├── classifiers/
│   ├── regex_classifier.py    # Tier 1: 60+ regex patterns
│   ├── ml_classifier.py       # Tier 2: sentence-transformers + LogisticRegression
│   └── llm_classifier.py      # Tier 3: Groq few-shot fallback
├── pipeline/
│   └── hybrid_classifier.py   # Orchestrator
├── api/
│   └── main.py                # FastAPI REST API
├── app/
│   └── streamlit_app.py       # Streamlit UI
├── evaluation/
│   └── evaluate.py            # Metrics + confusion matrix
├── data/
│   ├── generate_dataset.py    # Synthetic dataset generator
│   └── processed/
│       ├── train.csv          # 960 labeled log samples
│       └── test.csv           # 240 held-out samples
├── config.py
├── requirements.txt
└── .env.example
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| Core framework | Python, Scikit-learn, Pandas |
| Embeddings | `sentence-transformers` (`all-MiniLM-L6-v2`) |
| ML classifier | `LogisticRegression` (sklearn) |
| LLM | Groq (`llama-3.3-70b-versatile`) — free tier |
| Frontend | Streamlit |
| Backend | FastAPI |

---

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
# Edit .env and add your GROQ_API_KEY (get it free at https://console.groq.com)
```

### 3. Generate dataset and train ML model

```bash
python data/generate_dataset.py
python classifiers/ml_classifier.py
```

---

## Running the App

### Streamlit UI (recommended)

```bash
streamlit run app/streamlit_app.py
```

Features:
- **Single Log** tab — classify one log message, see label + method + confidence
- **Batch Classification** tab — upload a CSV or paste log lines, download results
- **Evaluation** tab — run against the test set, view confusion matrix and tier breakdown

### FastAPI backend

```bash
uvicorn api.main:app --reload
```

Endpoints:
- `GET /health`
- `POST /classify` — `{"text": "..."}` → `{"label": "...", "confidence": 0.99, "method": "regex"}`
- `POST /classify/batch` — `{"texts": [...]}` → `{"results": [...]}`

### Evaluation script

```bash
python evaluation/evaluate.py
```

Outputs a classification report, confusion matrix PNG, and tier breakdown chart.

---

## Results

Evaluated on 240 held-out test samples:

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Security Alert | 1.00 | 1.00 | 1.00 |
| Resource Usage | 0.99 | 1.00 | 0.99 |
| Workflow Error | 1.00 | 0.99 | 0.99 |
| **Overall accuracy** | | | **100%** |

**Tier usage on test set:** 87.5% Regex · 12.5% ML · 0% LLM

The LLM tier activates for genuinely ambiguous or novel logs not captured by the first two tiers.

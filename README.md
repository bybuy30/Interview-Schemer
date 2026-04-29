# AI Resume Platform

A single-page Flask application for building, analyzing, and improving resumes with a local-first AI pipeline.

The app combines:

- Flask for backend and UI rendering
- TF-IDF + Logistic Regression for intent classification
- Flan-T5 for local text rewriting and interview question generation
- TF-IDF + Adzuna for job matching
- Session-based resume memory and chat history

## Features

- Single-page dark UI with chat on the left and dynamic work tabs on the right
- Structured resume extraction from natural chat input
- Clean separation between chat replies and stored resume data
- Resume Analyzer with ATS-style feedback
- Resume Builder with live sync from chatbot updates
- Dashboard with visual completeness and scoring widgets
- Job Search using resume-based matching
- Interview Schemer with locally generated questions
- Local-first pipeline without Gemini/OpenAI dependency in the active runtime

## Architecture

Main chat flow:

1. User sends a message
2. `predict_intent()` classifies the message
3. `extract_resume_entities()` extracts structured resume-safe data
4. `enhance_extracted_entities()` rewrites structured content with Flan-T5
5. `update_resume()` stores only structured data in `session["resume_data"]`
6. Local reply logic generates the assistant response
7. Optional interview questions are generated locally
8. Jobs are matched using TF-IDF + Adzuna

High-level pipeline:

```text
User Input
-> ML Intent Classifier
-> Structured Resume Extraction
-> Flan-T5 Resume Text Enhancement
-> Resume JSON Update

Optional:
-> Flan-T5 Interview Questions

Job Matching:
-> Resume JSON to text
-> TF-IDF + Adzuna ranking
```

## Project Structure

```text
ResumeAnalyzerBuilder/
├── app.py
├── README.md
├── requirements.txt
├── train_model.py
├── data/
│   └── dataset.csv
├── ml/
│   ├── ml_integration.py
│   ├── train_model.py
│   ├── intent_classifier.pkl
│   ├── model.pkl
│   └── vectorizer.pkl
├── resume_ai/
│   └── nlp_pipeline.py
├── templates/
├── static/
├── utils/
└── config/
```

## Requirements

- Python 3.11 recommended
- `pip`
- Internet once for downloading Python packages
- Internet once for downloading the Flan-T5 model weights if not already cached
- Adzuna credentials only if you want live external job results

## Installation

From the project root:

```powershell
cd C:\Users\Bilal\OneDrive\Desktop\Mini\ResumeAnalyzerBuilder
pip install -r requirements.txt
```

## Environment Variables
Optional environment variables:

```env
LOCAL_TEXT_MODEL=google/flan-t5-base
ADZUNA_APP_ID=your_adzuna_app_id
ADZUNA_APP_KEY=your_adzuna_app_key (for job matching)
```

You can place them in a `.env` file in the project root:

```env
LOCAL_TEXT_MODEL=google/flan-t5-base
ADZUNA_APP_ID=your_adzuna_app_id
ADZUNA_APP_KEY=your_adzuna_app_key
```

## Train the Intent Classifier

The intent classifier uses:

- preprocessing in `resume_ai/nlp_pipeline.py`
- `TfidfVectorizer(ngram_range=(1, 2))`
- `LogisticRegression(max_iter=1000, class_weight="balanced")`

To train:

```powershell
python train_model.py
```

This saves:

- `ml/intent_classifier.pkl`
- `ml/model.pkl`
- `ml/vectorizer.pkl`

The training script also prints:

- dataset size
- per-intent distribution
- training classification report
- sample predictions

## Run the App

```powershell
python app.py
```

Open:

[http://127.0.0.1:5000](http://127.0.0.1:5000)

## How to Use

### 1. Build resume via chat

Type natural input such as:

- `I know Python, Flask and SQL`
- `I worked as a backend developer at a startup`
- `I built an AI resume analyzer project`
- `I completed my B.Tech in Computer Science`

The app will:

- classify the message
- extract structured resume data
- rewrite the extracted content locally when helpful
- update the live resume JSON

### 2. Analyze a resume

Use the `Resume Analyzer` tab to upload a PDF or DOCX and view:

- ATS score
- keyword match
- missing skills
- suggestions

### 3. Generate a resume document

Use the `Resume Builder` tab and click `Generate Resume DOCX`.

### 4. Search jobs

Use the `Job Search` tab to fetch ranked jobs based on:

- skills
- experience
- inferred target role

### 5. Generate interview questions

Use the `Interview Schemer` tab or say:

- `prepare me for interview`
- `give me interview questions`

## Intents Supported

The current classifier is trained for:

- `skills`
- `experience`
- `education`
- `projects`
- `summary`
- `hobbies`
- `languages`
- `interview`
- `job_search`
- `greeting`
- `general`

## Local AI Notes

The current runtime uses Flan-T5 locally through Hugging Face Transformers.

Important:

- The first run may take time because model weights may download and cache
- After caching, generation runs locally
- No Gemini/OpenAI quota is required for the active chat path

## Troubleshooting

### The app says model files are missing

Retrain the classifier:

```powershell
python train_model.py
```

### The app starts but chat fails on first AI request

Make sure `transformers` and `torch` are installed:

```powershell
pip install transformers torch
```

### Flan-T5 is slow on CPU

This is normal on some machines, especially on first load. The model is cached globally and should not reload per request.

### Job search shows no real jobs

Set Adzuna credentials:

```env
ADZUNA_APP_ID=your_adzuna_app_id
ADZUNA_APP_KEY=your_adzuna_app_key
```

### Python process seems stuck on an old version

Kill old Python processes and restart:

```powershell
Get-Process python -ErrorAction SilentlyContinue | Stop-Process -Force
python app.py
```

## Development Notes

- Main Flask app: [`app.py`](C:/Users/Bilal/OneDrive/Desktop/Mini/ResumeAnalyzerBuilder/app.py)
- Local ML/AI helpers: [`ml/ml_integration.py`](C:/Users/Bilal/OneDrive/Desktop/Mini/ResumeAnalyzerBuilder/ml/ml_integration.py)
- Dataset: [`data/dataset.csv`](C:/Users/Bilal/OneDrive/Desktop/Mini/ResumeAnalyzerBuilder/data/dataset.csv)
- Training script: [`ml/train_model.py`](C:/Users/Bilal/OneDrive/Desktop/Mini/ResumeAnalyzerBuilder/ml/train_model.py)
- Preprocessing: [`resume_ai/nlp_pipeline.py`](C:/Users/Bilal/OneDrive/Desktop/Mini/ResumeAnalyzerBuilder/resume_ai/nlp_pipeline.py)

## Future Improvements

- Add real validation split and accuracy tracking for intent classification
- Save editable builder changes back into session/API routes
- Add persistent user accounts and resume storage
- Add caching for job search responses
- Support smaller local text models for faster CPU-only inference

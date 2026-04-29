import json
import os
import pickle
import re
from typing import Any

import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()

SYSTEM_PROMPT = """You are an AI Resume Assistant.

You:
- understand user input
- extract structured resume data
- improve wording
- ask follow-up questions
- DO NOT store casual conversation in resume

Rules:
- Keep resume data clean and structured
- Be conversational but precise
- Ask for missing details"""

GEMINI_MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")

if GOOGLE_API_KEY:
    genai.configure(api_key=GOOGLE_API_KEY)

model_path = os.path.join(os.path.dirname(__file__), "model.pkl")
vectorizer_path = os.path.join(os.path.dirname(__file__), "vectorizer.pkl")

model = None
vectorizer = None

try:
    with open(model_path, "rb") as model_file:
        model = pickle.load(model_file)
    with open(vectorizer_path, "rb") as vectorizer_file:
        vectorizer = pickle.load(vectorizer_file)
except Exception as exc:
    print(f"Warning: ML models not loaded. Error: {exc}")


def _require_gemini() -> None:
    if not GOOGLE_API_KEY:
        raise RuntimeError("GOOGLE_API_KEY or GEMINI_API_KEY is missing. Set one before starting Flask.")


def _normalize_intent(intent: str) -> str:
    mapping = {
        "skill": "skills",
        "skills": "skills",
        "experience": "experience",
        "work_experience": "experience",
        "employment": "experience",
        "education": "education",
        "project": "projects",
        "projects": "projects",
        "summary": "summary",
        "profile": "summary",
        "interview": "interview",
        "unknown": "general",
    }
    return mapping.get((intent or "").strip().lower(), "general")


def _keyword_intent(text: str) -> str:
    lowered = (text or "").lower()
    patterns = {
        "interview": ["prepare me", "interview", "mock interview"],
        "skills": ["skill", "python", "java", "sql", "aws", "docker", "tensorflow", "scikit"],
        "experience": ["worked", "experience", "job", "intern", "developer", "engineer", "startup"],
        "education": ["degree", "college", "university", "education", "btech", "bachelor", "master"],
        "projects": ["project", "built", "created", "developed", "made", "portfolio"],
        "summary": ["summary", "objective", "profile", "about me"],
    }
    for intent, keywords in patterns.items():
        if any(keyword in lowered for keyword in keywords):
            return intent
    return "general"


def predict_intent(text: str) -> str:
    if model is not None and vectorizer is not None:
        try:
            prediction = model.predict(vectorizer.transform([text]))[0]
            normalized = _normalize_intent(prediction)
            if normalized != "general":
                return normalized
        except Exception as exc:
            print(f"Intent prediction fallback triggered: {exc}")
    return _keyword_intent(text)


def _clean_text(text: str) -> str:
    normalized = re.sub(r"\s+", " ", (text or "").strip())
    normalized = re.sub(r"\b(i am|i'm)\b", "I am", normalized, flags=re.IGNORECASE)
    normalized = re.sub(r"\bpls\b", "please", normalized, flags=re.IGNORECASE)
    normalized = re.sub(r"\bml\b", "machine learning", normalized, flags=re.IGNORECASE)
    normalized = re.sub(r"\bai\b", "artificial intelligence", normalized, flags=re.IGNORECASE)
    normalized = re.sub(r"\bapi\b", "API", normalized, flags=re.IGNORECASE)
    normalized = re.sub(r"\bbackend dev\b", "backend developer", normalized, flags=re.IGNORECASE)
    normalized = re.sub(r"\bfrontend dev\b", "frontend developer", normalized, flags=re.IGNORECASE)
    normalized = re.sub(r"[^\w\s,.\-+/()]", "", normalized)
    return normalized.strip(" ,.")


def enhance_text_ml(user_input: str) -> str:
    cleaned = _clean_text(user_input)
    if not cleaned:
        return ""

    tokens = re.findall(r"[A-Za-z][A-Za-z0-9+#.\-]*", cleaned)
    tokens = [token for token in tokens if len(token) > 1]
    deduped_tokens = list(dict.fromkeys(tokens))

    expanded_keywords = {
        "python": "Python",
        "sql": "SQL",
        "ml": "Machine Learning",
        "machine": "Machine Learning",
        "tensorflow": "TensorFlow",
        "scikit": "scikit-learn",
        "flask": "Flask",
        "django": "Django",
        "fastapi": "FastAPI",
        "docker": "Docker",
        "aws": "AWS",
        "gcp": "Google Cloud",
        "azure": "Azure",
        "react": "React",
        "node": "Node.js",
        "api": "API Development",
        "backend": "Backend Development",
        "frontend": "Frontend Development",
        "data": "Data Analysis",
    }

    enriched_terms: list[str] = []
    for token in deduped_tokens:
        mapped = expanded_keywords.get(token.lower())
        if mapped and mapped not in enriched_terms:
            enriched_terms.append(mapped)

    if vectorizer is not None:
        try:
            feature_names = vectorizer.get_feature_names_out()
            vocab_hits = [term for term in deduped_tokens if term.lower() in feature_names]
            for term in vocab_hits[:8]:
                normalized = term.upper() if len(term) <= 4 else term.title()
                if normalized not in enriched_terms:
                    enriched_terms.append(normalized)
        except Exception as exc:
            print(f"TF-IDF enhancement fallback triggered: {exc}")

    if enriched_terms:
        return f"{cleaned}. Key terms: {', '.join(enriched_terms)}"
    return cleaned


def _build_history_text(history: list[dict[str, str]] | None) -> str:
    if not history:
        return "No prior conversation."
    recent_turns = history[-12:]
    return "\n".join(f"{item['role'].upper()}: {item['content']}" for item in recent_turns)


def _build_resume_json(resume_data: dict[str, Any] | None) -> str:
    try:
        return json.dumps(resume_data or {}, ensure_ascii=True, indent=2)
    except TypeError:
        return "{}"


def generate_gemini_response(history: list[dict[str, str]], system_prompt: str, resume_data: dict[str, Any]) -> str:
    _require_gemini()
    prompt = (
        f"{system_prompt}\n\n"
        f"Structured resume JSON:\n{_build_resume_json(resume_data)}\n\n"
        f"Conversation history:\n{_build_history_text(history)}\n\n"
        "Answer the latest user message with context from the resume and conversation."
    )
    model_instance = genai.GenerativeModel(
        GEMINI_MODEL_NAME,
        system_instruction=system_prompt,
        generation_config={
            "temperature": 0.55,
            "top_p": 0.9,
            "max_output_tokens": 500,
        },
    )
    response = model_instance.generate_content(prompt)
    return (response.text or "").strip()


def polish_with_gemini(user_input: str, ml_text: str, intent: str, history: list[dict[str, str]],
                       resume_data: dict[str, Any]) -> str:
    _require_gemini()
    prompt = (
        "Turn the latest user message into polished resume-ready content.\n"
        f"Detected intent: {_normalize_intent(intent)}\n"
        f"Original user input: {user_input}\n"
        f"ML-enhanced text: {ml_text}\n"
        f"Current resume JSON: {_build_resume_json(resume_data)}\n\n"
        "Return concise plain text only. If the user gave resume content, improve it professionally. "
        "If details are incomplete, still return the best structured content from what is known."
    )
    model_instance = genai.GenerativeModel(
        GEMINI_MODEL_NAME,
        system_instruction=SYSTEM_PROMPT,
        generation_config={
            "temperature": 0.35,
            "top_p": 0.9,
            "max_output_tokens": 300,
        },
    )
    response = model_instance.generate_content(
        f"{prompt}\n\nRecent history:\n{_build_history_text(history)}"
    )
    return (response.text or "").strip()


def generate_conversational_reply(user_input: str, intent: str, ai_text: str, history: list[dict[str, str]],
                                  resume_data: dict[str, Any], jobs: list[dict[str, Any]] | None = None) -> str:
    enriched_history = list(history)
    enriched_history.append({
        "role": "system",
        "content": (
            f"Detected intent: {_normalize_intent(intent)}. "
            f"Latest polished resume content: {ai_text}. "
            f"Job suggestions available: {json.dumps((jobs or [])[:3])}. "
            "Acknowledge the user naturally, ask one useful follow-up when details are missing, and keep the reply concise."
        ),
    })
    return generate_gemini_response(enriched_history, SYSTEM_PROMPT, resume_data)


def generate_interview_questions(resume_data: dict[str, Any], target_role: str, history: list[dict[str, str]] | None = None) -> list[str]:
    _require_gemini()
    prompt = (
        "Generate 8 interview questions based on this resume and target job role.\n"
        "Include a balanced mix of role-based questions, project-based questions, and skill-based questions.\n"
        f"Target job role: {target_role}\n"
        f"Resume JSON:\n{_build_resume_json(resume_data)}\n"
        f"Conversation history:\n{_build_history_text(history)}\n\n"
        "Return a JSON array of exactly 8 concise interview questions."
    )
    model_instance = genai.GenerativeModel(
        GEMINI_MODEL_NAME,
        generation_config={
            "temperature": 0.6,
            "response_mime_type": "application/json",
            "max_output_tokens": 500,
        },
    )
    response = model_instance.generate_content(prompt)
    raw_text = (response.text or "").strip()
    try:
        parsed = json.loads(raw_text)
        if isinstance(parsed, list):
            return [str(item).strip() for item in parsed if str(item).strip()][:8]
    except Exception:
        pass
    return [line.lstrip("1234567890.- ").strip() for line in raw_text.splitlines() if line.strip()][:8]

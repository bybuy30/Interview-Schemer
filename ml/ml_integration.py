import json
import os
import pickle
import re
from typing import Any

from resume_ai.nlp_pipeline import preprocess_text
from transformers import pipeline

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

FLAN_MODEL_NAME = os.getenv("LOCAL_TEXT_MODEL", "google/flan-t5-base")
GEMINI_MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")

model_path = os.path.join(os.path.dirname(__file__), "intent_classifier.pkl")
legacy_model_path = os.path.join(os.path.dirname(__file__), "model.pkl")
vectorizer_path = os.path.join(os.path.dirname(__file__), "vectorizer.pkl")

model = None
vectorizer = None
_text_generator = None
_gemini_model = None

try:
    if os.path.exists(model_path):
        with open(model_path, "rb") as model_file:
            model = pickle.load(model_file)
    elif os.path.exists(legacy_model_path):
        with open(legacy_model_path, "rb") as legacy_model_file:
            model = pickle.load(legacy_model_file)
    with open(vectorizer_path, "rb") as vectorizer_file:
        vectorizer = pickle.load(vectorizer_file)
except Exception as exc:
    print(f"Warning: ML models not loaded. Error: {exc}")


def _get_text_generator():
    global _text_generator
    if _text_generator is None:
        _text_generator = pipeline("text2text-generation", model=FLAN_MODEL_NAME)
    return _text_generator


def _get_gemini_model():
    global _gemini_model
    if _gemini_model is not None:
        return _gemini_model
    if not GOOGLE_API_KEY:
        raise RuntimeError("Gemini API key is not configured.")
    try:
        import google.generativeai as genai
    except Exception as exc:
        raise RuntimeError(f"google-generativeai is not installed: {exc}") from exc

    genai.configure(api_key=GOOGLE_API_KEY)
    _gemini_model = genai.GenerativeModel(GEMINI_MODEL_NAME)
    return _gemini_model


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
        "hobbies": "hobbies",
        "languages": "languages",
        "interview": "interview",
        "job_search": "job_search",
        "greeting": "greeting",
        "general": "general",
        "unknown": "general",
    }
    return mapping.get((intent or "").strip().lower(), "general")


def _keyword_intent(text: str) -> str:
    lowered = (text or "").lower()
    patterns = {
        "greeting": ["hello", "hi", "hey", "good morning", "good evening", "what's up"],
        "interview": ["prepare me", "interview", "mock interview", "test my knowledge"],
        "job_search": ["find jobs", "job openings", "recommend jobs", "search jobs", "job opportunities"],
        "skills": ["skill", "python", "java", "sql", "aws", "docker", "tensorflow", "scikit"],
        "experience": ["worked", "experience", "intern", "developer", "engineer", "startup"],
        "education": ["degree", "college", "university", "education", "btech", "bachelor", "master"],
        "projects": ["project", "built", "created", "developed", "made", "portfolio"],
        "summary": ["summary", "objective", "profile", "about me", "passionate", "motivated"],
        "languages": ["speak", "fluent", "language", "english", "hindi", "tamil", "spanish"],
        "hobbies": ["hobby", "enjoy", "like playing", "reading", "traveling", "photography"],
    }
    for intent, keywords in patterns.items():
        if any(keyword in lowered for keyword in keywords):
            return intent
    return "general"


def predict_intent(text: str) -> str:
    if model is not None and vectorizer is not None:
        try:
            processed_text = preprocess_text(text)
            prediction = model.predict(vectorizer.transform([processed_text]))[0]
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
        "scikit": "Scikit-Learn",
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

    enriched_terms = []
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


def enhance_resume_text(text: str, intent: str = "general") -> str:
    cleaned = _clean_text(text)
    if not cleaned:
        return ""

    prompts = {
        "skills": "Rewrite these resume skills professionally as concise ATS-friendly skill terms:",
        "experience": "Rewrite this experience entry as a strong professional resume bullet with action verbs and measurable impact when possible:",
        "projects": "Rewrite this project description professionally as a concise impact-focused resume bullet:",
        "summary": "Rewrite this profile statement professionally for a resume summary:",
        "education": "Rewrite this education detail professionally and concisely for a resume:",
        "general": "Rewrite this resume content professionally and concisely:",
    }
    prompt = f"{prompts.get(_normalize_intent(intent), prompts['general'])}\n{text}"

    try:
        generator = _get_text_generator()
        result = generator(prompt, max_length=100, truncation=True)
        return result[0]["generated_text"].strip()
    except Exception as exc:
        print(f"Local text enhancement fallback triggered: {exc}")
        return cleaned


def decide_response_type(intent: str, user_input: str) -> str:
    current_intent = _normalize_intent(intent)
    if current_intent in ["greeting", "general"]:
        return "simple"
    if current_intent in ["skills", "experience", "projects", "education", "hobbies", "languages", "summary"]:
        return "medium"
    if current_intent in ["interview", "job_search"]:
        return "complex"
    return "simple"


def simple_guided_response(intent: str, user_input: str, resume_data: dict[str, Any] | None = None,
                           history: list[dict[str, str]] | None = None) -> str:
    current_intent = _normalize_intent(intent)
    resume_data = resume_data or {}
    history = history or []

    skill_count = len(resume_data.get("skills", []))
    experience_count = len(resume_data.get("experience", []))
    project_count = len(resume_data.get("projects", []))
    education_count = len(resume_data.get("education", []))
    total_entries = skill_count + experience_count + project_count + education_count

    if total_entries == 0:
        if current_intent == "greeting":
            return (
                "Hi, I can help turn your background into a strong resume. "
                "Start with your current role, a past job, or a few key skills, and I'll organize it properly."
            )
        return (
            "I can help you build this step by step. "
            "Start with one of these: your skills, latest experience, education, or a project you want on the resume."
        )

    missing_sections = []
    if skill_count == 0:
        missing_sections.append("skills")
    if experience_count == 0:
        missing_sections.append("experience")
    if project_count == 0:
        missing_sections.append("projects")
    if education_count == 0:
        missing_sections.append("education")

    progress_bits = []
    if skill_count:
        progress_bits.append(f"{skill_count} skill{'s' if skill_count != 1 else ''}")
    if experience_count:
        progress_bits.append(f"{experience_count} experience entr{'ies' if experience_count != 1 else 'y'}")
    if project_count:
        progress_bits.append(f"{project_count} project{'s' if project_count != 1 else ''}")

    progress_text = ", ".join(progress_bits)
    if missing_sections:
        next_section = missing_sections[0]
        return (
            f"I've already captured {progress_text}. "
            f"Next, tell me about your {next_section} so I can strengthen the resume further."
        )

    return (
        "Your resume already has the main sections covered. "
        "If you want, I can help sharpen a bullet, suggest better wording, or generate interview questions."
    )


def flan_t5_response(user_input: str, intent: str = "general", resume_data: dict[str, Any] | None = None) -> str:
    current_intent = _normalize_intent(intent)
    resume_snapshot = json.dumps(resume_data or {}, ensure_ascii=True)
    prompt = (
        "You are an AI Resume Assistant. Reply in 1-2 concise sentences. "
        "Acknowledge the user's input, suggest one improvement if useful, and ask one follow-up when details are missing.\n"
        f"Intent: {current_intent}\n"
        f"Resume data: {resume_snapshot}\n"
        f"User input: {user_input}"
    )
    try:
        generator = _get_text_generator()
        result = generator(prompt, max_length=120, truncation=True)
        reply = result[0]["generated_text"].strip()
        return reply or fallback_response(current_intent)
    except Exception as exc:
        print(f"Flan-T5 response fallback triggered: {exc}")
        return fallback_response(current_intent)


def gemini_response(user_input: str, resume_data: dict[str, Any], history: list[dict[str, str]] | None = None,
                    intent: str = "general", jobs: list[dict[str, Any]] | None = None) -> str:
    model_instance = _get_gemini_model()
    history = history or []
    jobs = jobs or []
    history_text = "\n".join(f"{item['role'].upper()}: {item['content']}" for item in history[-10:])
    prompt = (
        f"{SYSTEM_PROMPT}\n\n"
        f"Intent: {_normalize_intent(intent)}\n"
        f"Resume JSON: {json.dumps(resume_data, ensure_ascii=True)}\n"
        f"Recent conversation: {history_text}\n"
        f"Job suggestions available: {json.dumps(jobs[:3], ensure_ascii=True)}\n"
        f"Latest user input: {user_input}\n\n"
        "Respond naturally, be concise, and ask one useful follow-up when needed."
    )
    response = model_instance.generate_content(prompt)
    return (response.text or "").strip()


def enhance_extracted_entities(extracted_data: dict[str, Any], intent: str) -> dict[str, Any]:
    current_intent = _normalize_intent(intent)
    if not extracted_data:
        return {}

    enhanced = json.loads(json.dumps(extracted_data))

    if current_intent == "experience":
        for item in enhanced.get("experience", []):
            if item.get("description"):
                item["description"] = enhance_resume_text(item["description"], "experience")
    elif current_intent == "projects":
        for item in enhanced.get("projects", []):
            if item.get("description"):
                item["description"] = enhance_resume_text(item["description"], "projects")
    elif current_intent == "education":
        for item in enhanced.get("education", []):
            parts = [item.get("degree", ""), item.get("college", ""), item.get("year", "")]
            joined = ", ".join(part for part in parts if part)
            if joined:
                item["details"] = enhance_resume_text(joined, "education")
    elif current_intent == "summary":
        if enhanced.get("summary"):
            enhanced["summary"] = enhance_resume_text(enhanced["summary"], "summary")
    elif current_intent == "skills":
        enhanced["skills"] = [_clean_text(skill).strip().title() for skill in enhanced.get("skills", []) if _clean_text(skill).strip()]

    return enhanced


def fallback_response(intent: str, extracted_data: dict[str, Any] | None = None) -> str:
    extracted_data = extracted_data or {}
    current_intent = _normalize_intent(intent)

    if current_intent == "skills":
        return "Got it, I've added that skill. Any tools or frameworks?"
    if current_intent == "experience":
        return "Nice experience. What technologies did you use?"
    if current_intent == "education":
        return "Great, I've captured that education detail. Do you want to add your graduation year too?"
    if current_intent == "projects":
        return "That sounds like a strong project. What technologies or impact should I include?"
    if current_intent == "summary":
        return "Nice direction. Want me to sharpen that into a stronger professional summary?"
    if current_intent == "hobbies":
        return "Got it. If you want, I can keep adding a few hobbies that show personality."
    if current_intent == "languages":
        return "Perfect. Are you fluent, conversational, or basic in those languages?"
    if current_intent == "interview":
        return "I can generate interview questions from your resume context right away."
    if current_intent == "job_search":
        return "I'll look for roles that fit your skills and experience."
    if current_intent == "greeting":
        return "Hi. Tell me about your skills, experience, projects, or job target."
    return "I'm here to help build your resume. You can tell me about skills, experience, education, or projects."


def generate_local_chat_reply(user_input: str, intent: str, extracted_data: dict[str, Any],
                              enhanced_data: dict[str, Any], jobs: list[dict[str, Any]] | None = None) -> str:
    current_intent = _normalize_intent(intent)
    base_reply = fallback_response(current_intent, extracted_data)
    jobs = jobs or []

    if current_intent == "skills" and enhanced_data.get("skills"):
        return f"Added these skills: {', '.join(enhanced_data['skills'])}. Any frameworks or tools to include?"
    if current_intent == "experience" and enhanced_data.get("experience"):
        latest = enhanced_data["experience"][-1]
        role = latest.get("role") or "that experience"
        company = f" at {latest['company']}" if latest.get("company") else ""
        return f"I've added {role}{company}. What technologies or impact should I highlight?"
    if current_intent == "projects" and enhanced_data.get("projects"):
        latest = enhanced_data["projects"][-1]
        project_name = f" {latest.get('name')}" if latest.get("name") else ""
        return f"I've captured your project{project_name}. Want to add outcomes or technologies?"
    if current_intent == "education" and enhanced_data.get("education"):
        latest = enhanced_data["education"][-1]
        degree = latest.get("degree") or "your education"
        return f"I've added {degree}. Do you want to include your score, year, or achievements too?"
    if current_intent == "job_search" and jobs:
        return f"I found {len(jobs)} relevant roles based on your resume. Open the Job Search tab to review them."
    if current_intent == "interview":
        return "I've generated interview questions based on your current resume. Check the Interview Schemer tab."
    if extracted_data:
        return base_reply
    return "I didn't detect a resume section to store from that message, but I can still guide you. Try sharing skills, experience, education, or projects."


def generate_response(user_input: str, intent: str, resume_data: dict[str, Any],
                      history: list[dict[str, str]] | None = None, gemini_calls: int = 0,
                      jobs: list[dict[str, Any]] | None = None,
                      extracted_data: dict[str, Any] | None = None,
                      enhanced_data: dict[str, Any] | None = None) -> tuple[str, bool]:
    response_type = decide_response_type(intent, user_input)
    extracted_data = extracted_data or {}
    enhanced_data = enhanced_data or extracted_data
    jobs = jobs or []

    if response_type == "simple":
        return simple_guided_response(intent, user_input, resume_data, history), False

    if response_type == "medium":
        try:
            return flan_t5_response(user_input, intent, resume_data), False
        except Exception as exc:
            print(f"Medium response fallback triggered: {exc}")
            return fallback_response(intent, extracted_data), False

    if response_type == "complex":
        if gemini_calls < 10:
            try:
                return gemini_response(user_input, resume_data, history, intent, jobs), True
            except Exception as exc:
                print(f"Gemini failed: {exc}")
        try:
            return flan_t5_response(user_input, intent, resume_data), False
        except Exception as exc:
            print(f"Complex Flan-T5 fallback triggered: {exc}")
            return fallback_response(intent, extracted_data), False

    return fallback_response(intent, extracted_data), False


def generate_interview_questions(resume_data: dict[str, Any], target_role: str | None = None,
                                 history: list[dict[str, str]] | None = None,
                                 gemini_calls: int = 0) -> tuple[list[str], bool]:
    prompt = (
        "Generate 8 interview questions based on this resume.\n"
        f"Target role: {target_role or 'Software Engineer'}\n"
        f"Skills: {resume_data.get('skills', [])}\n"
        f"Experience: {resume_data.get('experience', [])}\n"
        f"Projects: {resume_data.get('projects', [])}\n"
        "Mix role-based, project-based, and skill-based questions. Return one question per line."
    )

    try:
        generator = _get_text_generator()
        result = generator(prompt, max_length=200, truncation=True)
        generated = result[0]["generated_text"].strip()
        questions = [line.lstrip("1234567890.- ").strip() for line in generated.splitlines() if line.strip()]
        if questions:
            if len(questions) >= 6:
                return questions[:8], False
    except Exception as exc:
        print(f"Local interview generation fallback triggered: {exc}")

    if gemini_calls < 10:
        try:
            model_instance = _get_gemini_model()
            history_text = "\n".join(f"{item['role'].upper()}: {item['content']}" for item in (history or [])[-10:])
            gemini_prompt = (
                "Generate 8 interview questions based on this resume. "
                "Include role-based, project-based, and skill-based questions. Return one question per line.\n"
                f"Target role: {target_role or 'Software Engineer'}\n"
                f"Resume JSON: {json.dumps(resume_data, ensure_ascii=True)}\n"
                f"Recent history: {history_text}"
            )
            response = model_instance.generate_content(gemini_prompt)
            generated = (response.text or "").strip()
            questions = [line.lstrip("1234567890.- ").strip() for line in generated.splitlines() if line.strip()]
            if questions:
                return questions[:8], True
        except Exception as exc:
            print(f"Gemini interview fallback failed: {exc}")

    fallback_questions = [
        f"Tell me about your experience related to {target_role or 'this role'}.",
        "Which technologies are you strongest in, and how have you used them in real projects?",
        "Walk me through a project you built from scratch.",
        "Describe a challenging bug or technical issue you solved.",
        "How do you make your code scalable and maintainable?",
        "What trade-offs did you consider in your most important project?",
        "How have your skills improved through hands-on experience?",
        "What would you improve in one of the projects on your resume?",
    ]
    return fallback_questions, False

from flask import Flask, render_template, request, jsonify, send_file, session, redirect, url_for, render_template_string
from flask_cors import CORS
from werkzeug.utils import secure_filename
import os
import json
import pandas as pd
import io
from datetime import datetime, timedelta
from utils.resume_analyzer import ResumeAnalyzer
from utils.resume_builder import ResumeBuilder
from config.database import get_database_connection, save_resume_data, save_analysis_data, init_database, get_all_analysis
from config.job_roles import JOB_ROLES
from dashboard import DashboardManager
from feedback.feedback import FeedbackManager
import base64
from collections import Counter
from ml.ml_integration import (
    enhance_text_ml,
    generate_conversational_reply,
    generate_interview_questions as generate_interview_questions_ml,
    polish_with_gemini,
    predict_intent,
)
from utils.adzuna_integration import fetch_and_rank_jobs
import re

CHAT_PAGE_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AI Resume Platform</title>
    <style>
        :root {
            --bg: #f3efe7;
            --panel: #fffdf8;
            --panel-strong: #1e293b;
            --accent: #c2410c;
            --accent-soft: #fed7aa;
            --text: #172033;
            --muted: #64748b;
            --border: #e2ddd4;
            --user: #ea580c;
            --assistant: #0f766e;
        }
        * { box-sizing: border-box; }
        body {
            margin: 0;
            font-family: Georgia, "Times New Roman", serif;
            background:
                radial-gradient(circle at top left, #fff7ed 0%, transparent 35%),
                radial-gradient(circle at top right, #e0f2fe 0%, transparent 30%),
                linear-gradient(135deg, #f8f5ef 0%, #efe8dc 100%);
            color: var(--text);
            min-height: 100vh;
        }
        .shell {
            max-width: 1280px;
            margin: 0 auto;
            padding: 28px 18px 36px;
        }
        .hero-card, .panel {
            background: rgba(255, 253, 248, 0.92);
            border: 1px solid var(--border);
            border-radius: 24px;
            box-shadow: 0 18px 60px rgba(15, 23, 42, 0.08);
            backdrop-filter: blur(8px);
        }
        .hero-card { padding: 20px; margin-bottom: 18px; }
        h1 {
            font-size: clamp(2.1rem, 4vw, 4rem);
            line-height: 0.95;
            margin: 0 0 14px;
            letter-spacing: -0.04em;
        }
        .subtitle {
            font-size: 1rem;
            line-height: 1.65;
            color: var(--muted);
            max-width: 60ch;
            margin: 0 0 20px;
        }
        .nav-links {
            display: flex;
            flex-wrap: wrap;
            gap: 10px;
        }
        .nav-links a, .nav-links button {
            text-decoration: none;
            border: none;
            background: var(--panel-strong);
            color: white;
            padding: 12px 16px;
            border-radius: 999px;
            cursor: pointer;
            font-size: 0.92rem;
        }
        .nav-links button.secondary {
            background: transparent;
            color: var(--panel-strong);
            border: 1px solid var(--border);
        }
        .stat-grid {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 12px;
            padding: 18px;
        }
        .stat {
            background: linear-gradient(180deg, #fff 0%, #f8fafc 100%);
            border: 1px solid var(--border);
            border-radius: 18px;
            padding: 16px;
        }
        .stat-label {
            font-size: 0.85rem;
            color: var(--muted);
            margin-bottom: 8px;
        }
        .stat-value {
            font-size: 1.35rem;
            font-weight: bold;
        }
        .workspace {
            display: grid;
            grid-template-columns: 1fr 1.2fr;
            gap: 18px;
            align-items: start;
        }
        .chat-panel {
            padding: 18px;
        }
        .chat-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 12px;
            margin-bottom: 14px;
        }
        .chat-header h2, .resume-panel h2 {
            margin: 0;
            font-size: 1.35rem;
        }
        .hint {
            color: var(--muted);
            font-size: 0.92rem;
        }
        #messages {
            height: 520px;
            overflow-y: auto;
            padding: 8px 4px 8px 0;
        }
        .message {
            margin-bottom: 14px;
            display: flex;
        }
        .message.user { justify-content: flex-end; }
        .message.assistant { justify-content: flex-start; }
        .bubble {
            max-width: 82%;
            padding: 14px 16px;
            border-radius: 18px;
            white-space: pre-wrap;
            line-height: 1.5;
            border: 1px solid transparent;
        }
        .message.user .bubble {
            background: rgba(234, 88, 12, 0.10);
            border-color: rgba(234, 88, 12, 0.18);
        }
        .message.assistant .bubble {
            background: rgba(15, 118, 110, 0.09);
            border-color: rgba(15, 118, 110, 0.16);
        }
        .composer {
            display: grid;
            grid-template-columns: 1fr auto;
            gap: 12px;
            margin-top: 14px;
        }
        textarea {
            width: 100%;
            min-height: 74px;
            max-height: 220px;
            resize: vertical;
            border: 1px solid var(--border);
            border-radius: 18px;
            padding: 14px 16px;
            font: inherit;
            color: var(--text);
            background: #fff;
        }
        .send-btn {
            align-self: end;
            border: none;
            border-radius: 18px;
            background: var(--accent);
            color: white;
            padding: 0 20px;
            min-height: 54px;
            cursor: pointer;
            font-weight: bold;
        }
        .send-btn:disabled {
            opacity: 0.6;
            cursor: wait;
        }
        .tabs {
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
            margin-bottom: 14px;
        }
        .tab-btn {
            border: 1px solid var(--border);
            border-radius: 999px;
            padding: 8px 12px;
            background: white;
            cursor: pointer;
            font-size: 0.9rem;
        }
        .tab-btn.active {
            background: var(--panel-strong);
            color: white;
        }
        .tab-panel { display: none; }
        .tab-panel.active { display: block; }
        #resumeJson, .json-box {
            margin: 12px 0 0;
            background: #111827;
            color: #e5eefc;
            border-radius: 18px;
            padding: 16px;
            min-height: 420px;
            overflow: auto;
            font-size: 0.9rem;
            line-height: 1.55;
        }
        .card {
            border: 1px solid var(--border);
            border-radius: 16px;
            padding: 12px;
            background: white;
            margin-bottom: 12px;
        }
        .field {
            width: 100%;
            border: 1px solid var(--border);
            border-radius: 10px;
            padding: 10px;
            margin: 6px 0 10px;
        }
        .btn {
            border: none;
            border-radius: 10px;
            background: var(--panel-strong);
            color: white;
            padding: 10px 14px;
            cursor: pointer;
        }
        .status {
            min-height: 22px;
            color: var(--muted);
            margin-top: 10px;
            font-size: 0.92rem;
        }
        @media (max-width: 960px) {
            .workspace { grid-template-columns: 1fr; }
            #messages, #resumeJson {
                min-height: 360px;
                height: auto;
            }
        }
    </style>
</head>
<body>
        </section>
        <section class="hero-card stat-grid">
            <div class="stat"><div class="stat-label">Conversation memory</div><div class="stat-value" id="memoryCount">{{ history|length }} turns</div></div>
            <div class="stat"><div class="stat-label">Skills captured</div><div class="stat-value" id="skillCount">{{ resume.skills|length }}</div></div>
            <div class="stat"><div class="stat-label">Experience entries</div><div class="stat-value" id="experienceCount">{{ resume.experience|length }}</div></div>
            <div class="stat"><div class="stat-label">Projects captured</div><div class="stat-value" id="projectCount">{{ resume.projects|length }}</div></div>
            <button class="secondary" type="button" id="clearChatButton">Clear Chat</button>
        </section>

        <section class="workspace">
            <div class="panel chat-panel">
                <div class="chat-header">
                    <div>
                        <h2>AI Resume Assistant</h2>
                        <div class="hint">Tell me about your skills, experience, projects, education, or career goals.</div>
                    </div>
                </div>
                <div id="messages"></div>
                <form id="chatForm" class="composer">
                    <textarea id="messageInput" placeholder="Example: I worked as a backend developer at a fintech startup and built Python APIs."></textarea>
                    <button class="send-btn" id="sendButton" type="submit">Send</button>
                </form>
                <div class="status" id="statusText"></div>
            </div>

            <div class="panel resume-panel" style="padding:18px;">
                <div class="tabs">
                    <button class="tab-btn active" data-tab="tab-analyzer">Resume Analyzer</button>
                    <button class="tab-btn" data-tab="tab-builder">Resume Builder</button>
                    <button class="tab-btn" data-tab="tab-dashboard">Dashboard</button>
                    <button class="tab-btn" data-tab="tab-jobs">Job Search</button>
                    <button class="tab-btn" data-tab="tab-interview">Interview Schemer</button>
                    <button class="tab-btn" data-tab="tab-json">Live Resume JSON</button>
                </div>
                <div id="tab-analyzer" class="tab-panel active">
                    <div class="card">
                        <h2>Resume Analyzer</h2>
                        <p class="hint">Upload PDF or DOCX for ATS analysis.</p>
                        <form id="analyzerForm">
                            <select class="field" id="categoryInput" name="category"></select>
                            <select class="field" id="roleInput" name="role"></select>
                            <input class="field" type="file" name="resume" accept=".pdf,.docx">
                            <button class="btn" type="submit">Analyze</button>
                        </form>
                        <pre class="json-box" id="analyzerResult"></pre>
                    </div>
                </div>
                <div id="tab-builder" class="tab-panel">
                    <div class="card"><h2>Resume Builder</h2><p class="hint">Download resume from captured JSON.</p><button class="btn" id="downloadResumeBtn" type="button">Generate Resume DOCX</button></div>
                </div>
                <div id="tab-dashboard" class="tab-panel">
                    <div class="card"><h2>Dashboard</h2><pre class="json-box" id="dashboardJson"></pre></div>
                </div>
                <div id="tab-jobs" class="tab-panel">
                    <div class="card"><h2>Job Search</h2><button class="btn" id="refreshJobsBtn" type="button">Fetch Top Jobs</button><pre class="json-box" id="jobsJson"></pre></div>
                </div>
                <div id="tab-interview" class="tab-panel">
                    <div class="card"><h2>Interview Schemer</h2><button class="btn" id="refreshInterviewBtn" type="button">Generate Questions</button><pre class="json-box" id="interviewJson"></pre></div>
                </div>
                <div id="tab-json" class="tab-panel">
                    <h2>Live Resume JSON</h2>
                    <pre id="resumeJson"></pre>
                </div>
            </div>
        </section>
    </div>

    <script>
        const initialMessages = {{ history|tojson }};
        let resumeData = {{ resume|tojson }};
        const messagesEl = document.getElementById("messages");
        const resumeEl = document.getElementById("resumeJson");
        const formEl = document.getElementById("chatForm");
        const inputEl = document.getElementById("messageInput");
        const sendButtonEl = document.getElementById("sendButton");
        const statusEl = document.getElementById("statusText");
        const clearChatButtonEl = document.getElementById("clearChatButton");
        const jobsJsonEl = document.getElementById("jobsJson");
        const interviewJsonEl = document.getElementById("interviewJson");
        const dashboardJsonEl = document.getElementById("dashboardJson");
        const jobRoles = {{ job_roles|tojson }};
        const initialDashboard = {{ dashboard_data|tojson }};

        function renderResume() {
            resumeEl.textContent = JSON.stringify(resumeData, null, 2);
            document.getElementById("skillCount").textContent = (resumeData.skills || []).length;
            document.getElementById("experienceCount").textContent = (resumeData.experience || []).length;
            document.getElementById("projectCount").textContent = (resumeData.projects || []).length;
        }

        function appendMessage(role, content) {
            const wrapper = document.createElement("div");
            wrapper.className = `message ${role}`;
            const bubble = document.createElement("div");
            bubble.className = "bubble";
            bubble.textContent = content;
            wrapper.appendChild(bubble);
            messagesEl.appendChild(wrapper);
            messagesEl.scrollTop = messagesEl.scrollHeight;
        }

        function renderHistory() {
            messagesEl.innerHTML = "";
            if (!initialMessages.length) {
                appendMessage("assistant", "Tell me about your background, and I'll start building your resume.");
                return;
            }
            initialMessages.forEach((message) => appendMessage(message.role, message.content));
        }

        async function clearChat() {
            const response = await fetch("/chat/reset", { method: "POST" });
            if (response.ok) {
                window.location.reload();
            }
        }
        function switchTab(tabId) {
            document.querySelectorAll(".tab-btn").forEach(btn => btn.classList.toggle("active", btn.dataset.tab === tabId));
            document.querySelectorAll(".tab-panel").forEach(panel => panel.classList.toggle("active", panel.id === tabId));
        }
        document.querySelectorAll(".tab-btn").forEach(btn => {
            btn.addEventListener("click", () => switchTab(btn.dataset.tab));
        });

        formEl.addEventListener("submit", async (event) => {
            event.preventDefault();
            const message = inputEl.value.trim();
            if (!message) return;

            appendMessage("user", message);
            inputEl.value = "";
            sendButtonEl.disabled = true;
            statusEl.textContent = "Thinking...";

            try {
                const response = await fetch("/chat", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ message })
                });
                const data = await response.json();
                if (!response.ok) {
                    throw new Error(data.message || "Something went wrong.");
                }
                appendMessage("assistant", data.reply);
                resumeData = data.resume;
                renderResume();
                jobsJsonEl.textContent = JSON.stringify(data.jobs || [], null, 2);
                interviewJsonEl.textContent = JSON.stringify(data.interview_questions || [], null, 2);
                document.getElementById("memoryCount").textContent = `${data.history_length || 0} turns`;
                statusEl.textContent = data.extracted_data && Object.keys(data.extracted_data).length
                    ? "Structured resume data updated."
                    : "No resume entities captured from that message.";
            } catch (error) {
                appendMessage("assistant", `I couldn't complete that request: ${error.message}`);
                statusEl.textContent = "Request failed.";
            } finally {
                sendButtonEl.disabled = false;
                inputEl.focus();
            }
        });

        clearChatButtonEl.addEventListener("click", clearChat);
        document.getElementById("refreshJobsBtn").addEventListener("click", async () => {
            const response = await fetch("/jobs/recommendations");
            const data = await response.json();
            jobsJsonEl.textContent = JSON.stringify(data.jobs || [], null, 2);
        });
        document.getElementById("refreshInterviewBtn").addEventListener("click", async () => {
            const response = await fetch("/interview/questions");
            const data = await response.json();
            interviewJsonEl.textContent = JSON.stringify(data.interview_questions || [], null, 2);
        });
        document.getElementById("analyzerForm").addEventListener("submit", async (event) => {
            event.preventDefault();
            const formData = new FormData(event.target);
            const response = await fetch("/analyzer", { method: "POST", body: formData });
            const data = await response.json();
            document.getElementById("analyzerResult").textContent = JSON.stringify(data, null, 2);
        });
        document.getElementById("downloadResumeBtn").addEventListener("click", async () => {
            const personalInfo = resumeData.personal_info || {};
            const payload = {
                name: personalInfo.full_name || "Candidate",
                email: personalInfo.email || "candidate@example.com",
                phone: personalInfo.phone || "0000000000",
                education: resumeData.education || [],
                experience: resumeData.experience || [],
                skills: resumeData.skills || []
            };
            const response = await fetch("/generate_resume", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(payload)
            });
            if (!response.ok) {
                statusEl.textContent = "Resume generation failed.";
                return;
            }
            const blob = await response.blob();
            const url = URL.createObjectURL(blob);
            const a = document.createElement("a");
            a.href = url;
            a.download = "resume.docx";
            a.click();
            URL.revokeObjectURL(url);
        });
        function populateAnalyzerSelectors() {
            const categoryInput = document.getElementById("categoryInput");
            const roleInput = document.getElementById("roleInput");
            const categories = Object.keys(jobRoles || {});
            categoryInput.innerHTML = categories.map(category => `<option value="${category}">${category}</option>`).join("");
            function renderRoles() {
                const currentCategory = categoryInput.value;
                const roles = Object.keys((jobRoles && jobRoles[currentCategory]) || {});
                roleInput.innerHTML = roles.map(role => `<option value="${role}">${role}</option>`).join("");
            }
            categoryInput.addEventListener("change", renderRoles);
            renderRoles();
        }
        async function loadDashboard() {
            const response = await fetch("/dashboard/data");
            const data = await response.json();
            dashboardJsonEl.textContent = JSON.stringify(data, null, 2);
        }

        renderHistory();
        renderResume();
        jobsJsonEl.textContent = "[]";
        interviewJsonEl.textContent = "[]";
        dashboardJsonEl.textContent = JSON.stringify(initialDashboard, null, 2);
        populateAnalyzerSelectors();
        loadDashboard();
    </script>
</body>
</html>
"""

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['SECRET_KEY'] = 'your-secret-key'

# Enable CORS for API requests
CORS(app)

# Initialize components
resume_analyzer = ResumeAnalyzer()  # Renamed for clarity
resume_builder = ResumeBuilder()    # Renamed for clarity
dashboard_manager = DashboardManager()
feedback_manager = FeedbackManager()
job_roles = JOB_ROLES

# Initialize database
init_database(app)

# Ensure upload folder exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

def get_default_chat_resume():
    return {
        "personal_info": {
            "full_name": "",
            "email": "",
            "phone": "",
        },
        "skills": [],
        "experience": [],
        "education": [],
        "projects": [],
        "summary": ""
    }


def normalize_intent(intent):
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
    }
    return mapping.get((intent or "").strip().lower(), "general")


def append_unique(items, value):
    if value and value not in items:
        items.append(value)


def normalize_skill(skill_text):
    normalized = re.sub(r"\s+", " ", (skill_text or "").strip(" ."))
    if not normalized:
        return ""
    if normalized.upper() in {"SQL", "API", "AWS", "GCP"}:
        return normalized.upper()
    return normalized.title()


def parse_experience_entry(enhanced_text):
    text = re.sub(r"\s+", " ", (enhanced_text or "").strip())
    role_match = re.search(r"\b(?:as|worked as|serving as|role of)\s+([^.,;]+)", text, re.IGNORECASE)
    company_match = re.search(r"\b(?:at|with|for)\s+([^.,;]+)", text, re.IGNORECASE)
    role = role_match.group(1).strip(" .") if role_match else ""
    role = re.split(r"\b(?:at|with|for)\b", role, maxsplit=1, flags=re.IGNORECASE)[0].strip(" .")
    company = company_match.group(1).strip(" .") if company_match else ""
    company = re.split(r"\b(?:building|developing|creating|where|and)\b", company, maxsplit=1, flags=re.IGNORECASE)[0].strip(" .")
    return {
        "role": role,
        "company": company,
        "description": text
    }


def parse_project_entry(enhanced_text):
    text = re.sub(r"\s+", " ", (enhanced_text or "").strip())
    name = ""
    tech = []
    if ":" in text:
        name = text.split(":", 1)[0].strip()
    else:
        name = "Project"

    tech_matches = re.findall(
        r"\b(Python|Flask|FastAPI|Django|React|Node\.js|SQL|TensorFlow|scikit-learn|Docker|AWS|GCP|Azure|JavaScript|TypeScript)\b",
        text,
        re.IGNORECASE
    )
    tech = list(dict.fromkeys(match if match.isupper() else match.title() for match in tech_matches))
    return {
        "name": name,
        "technologies": tech,
        "description": text
    }


KNOWN_SKILLS = {
    "python", "java", "javascript", "typescript", "react", "node", "node.js", "flask",
    "django", "fastapi", "sql", "mysql", "postgresql", "mongodb", "docker", "kubernetes",
    "aws", "azure", "gcp", "tensorflow", "pytorch", "scikit-learn", "git", "redis", "api"
}

SKILL_ALIASES = {
    "machine learning": "Machine Learning",
    "artificial intelligence": "Artificial Intelligence",
    "scikit learn": "Scikit-Learn",
    "scikit-learn": "Scikit-Learn",
    "node.js": "Node.js",
    "node js": "Node.js",
    "google cloud": "Google Cloud",
    "backend development": "Backend Development",
    "frontend development": "Frontend Development",
    "data analysis": "Data Analysis",
}


def looks_casual_conversation(user_input):
    lowered = (user_input or "").strip().lower()
    if not lowered:
        return True
    casual_tokens = {
        "hi", "hello", "hey", "thanks", "thank you", "how are you", "what's up",
        "good morning", "good evening", "ok", "okay", "cool", "great"
    }
    return lowered in casual_tokens or len(lowered.split()) <= 2 and lowered in {"yes", "no", "sure"}


def extract_resume_entities(user_input, intent):
    current_intent = normalize_intent(intent)
    text = re.sub(r"\s+", " ", (user_input or "").strip())
    lowered = text.lower()
    if not text or current_intent not in {"skills", "experience", "education", "projects"}:
        return {}
    if looks_casual_conversation(text):
        return {}

    if current_intent == "skills":
        extracted_skills = []
        for phrase, normalized in SKILL_ALIASES.items():
            if phrase in lowered and normalized not in extracted_skills:
                extracted_skills.append(normalized)
        tokens = re.findall(r"[A-Za-z][A-Za-z0-9.+#-]*", text)
        for token in tokens:
            cleaned = token.strip().lower()
            if cleaned in KNOWN_SKILLS:
                normalized = normalize_skill(token)
                if normalized and normalized not in extracted_skills:
                    extracted_skills.append(normalized)
        return {"skills": extracted_skills}

    if current_intent == "experience":
        entry = parse_experience_entry(text)
        if not entry.get("role") and not entry.get("company"):
            return {}
        return {"experience": [entry]}

    if current_intent == "education":
        degree_match = re.search(r"\b(B\.?Tech|M\.?Tech|B\.?E|M\.?E|BSc|MSc|BCA|MCA|MBA|Bachelor[^,.;]*|Master[^,.;]*)\b", text, re.IGNORECASE)
        college_match = re.search(r"\b(at|from)\s+([^,.;]+)", text, re.IGNORECASE)
        year_match = re.search(r"\b(19|20)\d{2}\b", text)
        entry = {
            "degree": (degree_match.group(0) if degree_match else "").strip(),
            "college": (college_match.group(2) if college_match else "").strip(),
            "year": year_match.group(0) if year_match else "",
        }
        if not any(entry.values()):
            return {}
        return {"education": [entry]}

    if current_intent == "projects":
        project = parse_project_entry(text)
        if not project.get("description") or project.get("name") == "Project" and not project.get("technologies"):
            return {}
        return {"projects": [project]}

    return {}


def update_resume(resume, intent, extracted_data):
    current_intent = normalize_intent(intent)
    if current_intent not in {"skills", "experience", "education", "projects"}:
        return resume
    if not extracted_data:
        return resume
    resume.setdefault("skills", [])
    resume.setdefault("experience", [])
    resume.setdefault("education", [])
    resume.setdefault("projects", [])
    resume.setdefault("summary", "")

    if current_intent == "skills":
        for skill in extracted_data.get("skills", []):
            normalized = normalize_skill(skill)
            if normalized:
                append_unique(resume["skills"], normalized)
    elif current_intent == "experience":
        for entry in extracted_data.get("experience", []):
            if entry and entry.get("description") and entry not in resume["experience"]:
                resume["experience"].append(entry)
    elif current_intent == "education":
        for entry in extracted_data.get("education", []):
            if entry and any((entry.get("degree"), entry.get("college"), entry.get("year"))) and entry not in resume["education"]:
                resume["education"].append(entry)
    elif current_intent == "projects":
        for entry in extracted_data.get("projects", []):
            if entry and entry.get("description") and entry not in resume["projects"]:
                resume["projects"].append(entry)
    return resume


def build_dashboard_data():
    analysis_data = get_all_analysis()
    total_resumes = len(analysis_data)
    avg_ats_score = 0.0
    high_performing = 0
    success_rate = 0.0
    skill_distribution = Counter()
    resumes_by_category = Counter()
    recent_resumes = []

    if total_resumes > 0:
        total_ats_score = sum(row['ats_score'] for row in analysis_data)
        avg_ats_score = round(total_ats_score / total_resumes, 2)
        high_performing = sum(1 for row in analysis_data if row['ats_score'] >= 80)
        success_rate = round((high_performing / total_resumes) * 100, 2)

        for row in analysis_data:
            skills_str = row['skills'] if row['skills'] is not None else ''
            skills = eval(skills_str) if skills_str else []
            if isinstance(skills, dict):
                skills = skills.get('technical', []) + skills.get('soft', [])
            if isinstance(skills, list):
                skill_distribution.update(skills)
            target_category = row['target_category'] if row['target_category'] else 'Unknown'
            resumes_by_category[target_category] += 1

        recent_resumes = [
            {
                'filename': f"Resume_{row['resume_id']}",
                'upload_date': row['created_at'],
                'job_category': row['target_category'],
                'job_role': row['target_role'],
                'ats_score': row['ats_score']
            }
            for row in sorted(analysis_data, key=lambda x: x['created_at'], reverse=True)[:5]
        ]

    return {
        'total_resumes': total_resumes,
        'avg_ats_score': avg_ats_score,
        'high_performing': high_performing,
        'success_rate': success_rate,
        'skill_distribution': dict(skill_distribution.most_common(8)),
        'resumes_by_category': dict(resumes_by_category),
        'recent_resumes': recent_resumes
    }


def resume_to_text(resume):
    sections = []
    sections.extend(resume.get("skills", []))
    sections.extend(item.get("description", item.get("details", "")) for item in resume.get("experience", []))
    sections.extend(
        " ".join(part for part in [item.get("degree", ""), item.get("college", ""), item.get("year", ""), item.get("details", "")] if part)
        for item in resume.get("education", [])
    )
    sections.extend(item.get("description", "") for item in resume.get("projects", []))
    if resume.get("summary"):
        sections.append(resume["summary"])
    return "\n".join(section for section in sections if section)


def infer_job_title(resume):
    experience = resume.get("experience", [])
    for entry in experience:
        if entry.get("role"):
            return entry["role"]

    skills_text = " ".join(resume.get("skills", [])).lower()
    if "python" in skills_text or "flask" in skills_text or "api" in skills_text:
        return "Backend Developer"
    if "machine learning" in skills_text or "tensorflow" in skills_text or "scikit-learn" in skills_text:
        return "Machine Learning Engineer"
    if "react" in skills_text or "javascript" in skills_text:
        return "Frontend Developer"
    return "Software Engineer"


def has_enough_resume_data(resume):
    return bool(resume.get("skills")) or bool(resume.get("experience")) or bool(resume.get("projects"))


def generate_interview_questions(resume_data):
    role = infer_job_title(resume_data)
    history = session.get("history", [])
    return generate_interview_questions_ml(resume_data, role, history)

def load_image(image_name):
    """Load image from static directory"""
    try:
        image_path = os.path.join('static', 'assets', image_name)
        with open(image_path, "rb") as f:
            image_bytes = f.read()
        encoded = base64.b64encode(image_bytes).decode()
        return f"data:image/jpeg;base64,{encoded}"
    except Exception as e:
        print(f"Error loading image {image_name}: {e}")
        return None

@app.route('/')
def home():
    session['page'] = 'home'
    session.setdefault("history", [])
    session.setdefault("resume_data", get_default_chat_resume())
    return render_template_string(
        CHAT_PAGE_TEMPLATE,
        session=session,
        history=session["history"],
        resume=session["resume_data"],
        job_roles=job_roles,
        dashboard_data=build_dashboard_data()
    )

@app.route('/analyzer', methods=['GET', 'POST'])
def analyzer_route():  # Renamed to avoid conflict with resume_analyzer variable
    session['page'] = 'home'
    if request.method == 'GET':
        return redirect(url_for('home'))
    if request.method == 'POST':
        try:
            category = request.form.get('category')
            role = request.form.get('role')
            file = request.files.get('resume')
            
            if not file or not category or not role:
                return jsonify({'status': 'error', 'message': 'Missing required fields: file, category, or role'}), 400
            
            # Validate file type
            filename = secure_filename(file.filename)
            if not (filename.endswith('.pdf') or filename.endswith('.docx')):
                return jsonify({'status': 'error', 'message': 'Unsupported file type. Please upload a PDF or DOCX file.'}), 400

            # Extract text based on file type
            text = ""
            if filename.endswith('.pdf'):
                file.seek(0)  # Reset file pointer
                text = resume_analyzer.extract_text_from_pdf(file)
            elif filename.endswith('.docx'):
                # Save the file temporarily to disk since python-docx needs a file path
                file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                file.save(file_path)
                try:
                    text = resume_analyzer.extract_text_from_docx(file_path)
                finally:
                    # Clean up the temporary file
                    if os.path.exists(file_path):
                        os.remove(file_path)
            
            if not text.strip():
                return jsonify({'status': 'error', 'message': 'No text extracted from the resume. Please ensure the file is not empty.'}), 400

            # Analyze resume
            if category not in job_roles or role not in job_roles[category]:
                return jsonify({'status': 'error', 'message': 'Invalid category or role selected.'}), 400

            role_info = job_roles[category][role]
            analysis = resume_analyzer.analyze_resume({'raw_text': text}, role_info)
            
            # Save resume data
            resume_data = {
                'personal_info': {
                    'name': analysis.get('name', ''),
                    'email': analysis.get('email', ''),
                    'phone': analysis.get('phone', ''),
                    'linkedin': analysis.get('linkedin', ''),
                    'github': analysis.get('github', ''),
                    'portfolio': analysis.get('portfolio', '')
                },
                'summary': analysis.get('summary', ''),
                'target_role': role,
                'target_category': category,
                'education': analysis.get('education', []),
                'experience': analysis.get('experience', []),
                'projects': analysis.get('projects', []),
                'skills': analysis.get('skills', []),
                'template': ''
            }
            
            resume_id = save_resume_data(resume_data)
            analysis_data = {
                'resume_id': resume_id,
                'ats_score': analysis['ats_score'],
                'keyword_match_score': analysis['keyword_match']['score'],
                'format_score': analysis['format_score'],
                'section_score': analysis['section_score'],
                'missing_skills': ','.join(analysis['keyword_match']['missing_skills']),
                'recommendations': ','.join(analysis['suggestions'])
            }
            save_analysis_data(resume_id, analysis_data)
            
            session['analytics_data'] = analysis
            session['resume_data'] = resume_data
            session['selected_resume_id'] = resume_id
            
            return jsonify({'status': 'success', 'analysis': session['analytics_data']})
        except Exception as e:
            return jsonify({'status': 'error', 'message': f'Error processing resume: {str(e)}'}), 500
    
    return redirect(url_for('home'))

@app.route('/get_roles')
def get_roles():
    category = request.args.get('category')
    if category in job_roles:
        roles = list(job_roles[category].keys())
        return jsonify({'roles': roles})
    return jsonify({'roles': []})

@app.route('/get_role_info')
def get_role_info():
    category = request.args.get('category')
    role = request.args.get('role')
    if category in job_roles and role in job_roles[category]:
        return jsonify(job_roles[category][role])
    return jsonify({'description': '', 'required_skills': []})

@app.route('/builder', methods=['GET', 'POST'])
def builder_route():
    session['page'] = 'home'
    if request.method == 'GET':
        return redirect(url_for('home'))
    if request.method == 'POST':
        try:
            # Parse form_data, defaulting to empty dict if not provided
            form_data_json = request.form.get('form_data', '{}')
            form_data = json.loads(form_data_json)
            if not isinstance(form_data, dict):
                raise ValueError("Invalid form data format")

            template = request.form.get('template', 'Modern')
            
            # Ensure form_data has the expected structure with default values
            default_form_data = {
                'personal_info': {
                    'full_name': '',
                    'email': '',
                    'phone': '',
                    'location': '',
                    'linkedin': '',
                    'portfolio': ''
                },
                'summary': '',
                'experience': [],
                'education': [],
                'projects': [],
                'skills_categories': {
                    'technical': [],
                    'soft': [],
                    'languages': [],
                    'tools': []
                },
                'template': 'Modern'
            }
            # Update default_form_data with the submitted form_data
            for key in default_form_data:
                if key not in form_data:
                    form_data[key] = default_form_data[key]
                elif isinstance(default_form_data[key], dict):
                    for subkey in default_form_data[key]:
                        if subkey not in form_data[key]:
                            form_data[key][subkey] = default_form_data[key][subkey]
            
            session['form_data'] = form_data
            
            if not form_data['personal_info']['full_name'] or not form_data['personal_info']['email']:
                return jsonify({'status': 'error', 'message': 'Full name and email are required'}), 400
            
            resume_data = {
                'personal_info': form_data['personal_info'],
                'summary': form_data.get('summary', ''),
                'experience': form_data.get('experience', []),  # Corrected from 'experiences' to 'experience'
                'education': form_data.get('education', []),
                'projects': form_data.get('projects', []),
                'skills': form_data.get('skills_categories', {
                    'technical': [], 'soft': [], 'languages': [], 'tools': []
                }),
                'skills_categories': form_data.get('skills_categories', {
                    'technical': [], 'soft': [], 'languages': [], 'tools': []
                }),
                'template': template
            }
            
            resume_buffer = resume_builder.generate_resume(resume_data)
            if resume_buffer:
                resume_id = save_resume_data(resume_data)
                session['selected_resume_id'] = resume_id
                filename = f"{form_data['personal_info']['full_name'].replace(' ', '_')}_resume.docx"
                return send_file(
                    resume_buffer,
                    download_name=filename,
                    as_attachment=True,
                    mimetype='application/vnd.openxmlformats-officedocument.wordprocessingml.document'
                )
            else:
                return jsonify({'status': 'error', 'message': 'Failed to generate resume'}), 500
        except Exception as e:
            return jsonify({'status': 'error', 'message': str(e)}), 500
    
    # Pass form_data to the template, defaulting to an empty dict if not in session
    form_data = session.get('form_data', {})
    return redirect(url_for('home'))

@app.route('/generate_resume', methods=['POST'])
def generate_resume_route():
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "No data provided"}), 400

        # Validate required fields
        required_fields = ['name', 'email', 'phone', 'education', 'experience', 'skills']
        missing_fields = [field for field in required_fields if not data.get(field)]
        if missing_fields:
            return jsonify({"error": f"Missing fields: {', '.join(missing_fields)}"}), 400

        # Use the builder instance to generate the resume
        resume_data = {
            'personal_info': {
                'full_name': data['name'],
                'email': data['email'],
                'phone': data['phone']
            },
            'summary': '',
            'experience': data['experience'],
            'education': data['education'],
            'projects': [],
            'skills': {
                'technical': data['skills'],
                'soft': [],
                'languages': [],
                'tools': []
            },
            'skills_categories': {
                'technical': data['skills'],
                'soft': [],
                'languages': [],
                'tools': []
            },
            'template': 'Modern'
        }
        resume_buffer = resume_builder.generate_resume(resume_data)
        if resume_buffer:
            filename = f"{data['name'].replace(' ', '_')}_resume.docx"
            return send_file(
                resume_buffer,
                download_name=filename,
                as_attachment=True,
                mimetype='application/vnd.openxmlformats-officedocument.wordprocessingml.document'
            )
        else:
            return jsonify({"error": "Failed to generate resume"}), 500
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/dashboard')
def dashboard():
    return redirect(url_for('home'))

@app.route('/select_resume/<int:resume_id>')
def select_resume(resume_id):
    session['selected_resume_id'] = resume_id
    return jsonify({'status': 'success'})

@app.route('/job_search')
def job_search():
    return redirect(url_for('home'))

@app.route('/feedback', methods=['GET', 'POST'])
def feedback():
    session['page'] = 'home'
    if request.method == 'POST':
        try:
            feedback_data = {
                'name': request.form.get('name'),
                'email': request.form.get('email'),
                'rating': int(request.form.get('rating')),
                'comments': request.form.get('comments')
            }
            feedback_manager.save_feedback(feedback_data)
            return jsonify({'status': 'success', 'message': 'Feedback submitted successfully'})
        except Exception as e:
            return jsonify({'status': 'error', 'message': str(e)}), 500
    
    return redirect(url_for('home'))

@app.route('/export_excel')
def export_excel():
    try:
        conn = get_database_connection()
        query = """
            SELECT 
                rd.name, rd.email, rd.phone, rd.linkedin, rd.github, rd.portfolio,
                rd.summary, rd.target_role, rd.target_category,
                rd.education, rd.experience, rd.projects, rd.skills,
                ra.ats_score, ra.keyword_match_score, ra.format_score, ra.section_score,
                ra.missing_skills, ra.recommendations,
                rd.created_at
            FROM resume_data rd
            LEFT JOIN resume_analysis ra ON rd.id = ra.resume_id
        """
        df = pd.read_sql_query(query, conn)
        output = io.BytesIO()
        with pd.ExcelWriter(output, engine='openpyxl') as writer:
            df.to_excel(writer, index=False, sheet_name='Resume Data')
        conn.close()
        output.seek(0)
        return send_file(
            output,
            download_name='resume_data.xlsx',
            as_attachment=True,
            mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'
        )
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500

@app.route('/chat', methods=['POST'])
def chat():
    try:
        data = request.get_json(silent=True) or {}
        user_input = (data.get("message") or "").strip()
        if not user_input:
            return jsonify({"message": "Message is required."}), 400

        session.setdefault("history", [])
        session.setdefault("resume_data", get_default_chat_resume())

        intent = predict_intent(user_input)
        history = session["history"]
        history.append({"role": "user", "content": user_input})
        ml_text = enhance_text_ml(user_input)
        extracted_data = extract_resume_entities(user_input, intent)
        updated_resume = update_resume(session["resume_data"], intent, extracted_data)
        session["resume_data"] = updated_resume
        ai_text = polish_with_gemini(
            user_input,
            ml_text,
            intent,
            history,
            session["resume_data"]
        )
        jobs = []
        interview_questions = []

        interview_triggers = [
            r"\bprepare me\b",
            r"\binterview questions?\b",
            r"\binterview prep\b",
            r"\bmock interview\b"
        ]
        wants_interview_prep = any(re.search(pattern, user_input.lower()) for pattern in interview_triggers)

        if has_enough_resume_data(updated_resume):
            resume_text = resume_to_text(updated_resume)
            job_title = infer_job_title(updated_resume)
            jobs = fetch_and_rank_jobs(resume_text, job_title)[:3]

        if wants_interview_prep:
            role = data.get("role") or infer_job_title(updated_resume)
            interview_questions = generate_interview_questions_ml(updated_resume, role, history)
            reply = generate_conversational_reply(
                user_input,
                "interview",
                ai_text,
                history,
                updated_resume,
                jobs
            )
        else:
            reply = generate_conversational_reply(
                user_input,
                intent,
                ai_text,
                history,
                updated_resume,
                jobs
            )

        if interview_questions:
            reply = (
                f"{reply}\n\nInterview questions:\n" +
                "\n".join(f"{index + 1}. {question}" for index, question in enumerate(interview_questions))
            )

        session["history"].append({"role": "assistant", "content": reply})
        session["history"] = session["history"][-24:]
        session.modified = True
        
        return jsonify({
            "reply": reply,
            "resume": updated_resume,
            "jobs": jobs[:5],
            "interview_questions": interview_questions,
            "extracted_data": extracted_data,
            "history_length": len(session["history"])
        })
    except Exception as e:
        return jsonify({"message": str(e)}), 500


@app.route('/chat/reset', methods=['POST'])
def reset_chat():
    session["history"] = []
    session["resume_data"] = get_default_chat_resume()
    session.modified = True
    return jsonify({"status": "success"})

@app.route('/interview_prep', methods=['GET'])
def interview_prep():
    role = request.args.get('role', 'Software Engineer')
    session.setdefault("resume_data", get_default_chat_resume())
    session.setdefault("history", [])
    questions = generate_interview_questions_ml(session["resume_data"], role, session["history"])
    return jsonify({"questions": questions})


@app.route('/interview/questions', methods=['GET'])
def interview_questions_route():
    session.setdefault("resume_data", get_default_chat_resume())
    interview_questions = generate_interview_questions(session["resume_data"])
    return jsonify({"interview_questions": interview_questions})


@app.route('/jobs/recommendations', methods=['GET'])
def jobs_recommendations_route():
    session.setdefault("resume_data", get_default_chat_resume())
    resume = session["resume_data"]
    resume_text = resume_to_text(resume)
    job_title = infer_job_title(resume)
    jobs = fetch_and_rank_jobs(resume_text, job_title)[:5] if resume_text else []
    return jsonify({"jobs": jobs})


@app.route('/dashboard/data', methods=['GET'])
def dashboard_data_route():
    return jsonify(build_dashboard_data())

@app.route('/match_jobs', methods=['POST'])
def match_jobs():
    try:
        data = request.json
        resume_text = data.get("resume_text", "")
        job_title = data.get("job_title", "Software Engineer")
        location = data.get("location", "us")
        
        ranked_jobs = fetch_and_rank_jobs(resume_text, job_title, location)
        return jsonify({"status": "success", "jobs": ranked_jobs})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, host='127.0.0.1', port=5000, use_reloader=False)

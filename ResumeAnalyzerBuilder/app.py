from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import os
from dotenv import load_dotenv
from resume_ai.ats_service import ATSService
from resume_ai.enhancement_service import EnhancementService
from resume_ai.generator_service import GeneratorService
from resume_ai.intent_service import IntentService
from resume_ai.interview_service import InterviewService
from resume_ai.job_service import JobService
from resume_ai.ranking_service import RankingService
from resume_ai.resume_store import ResumeStore
from resume_ai.schemas import (
    ATSRequest,
    ChatRequest,
    GenerateRequest,
    InterviewFeedbackRequest,
    InterviewRequest,
    JobRequest,
)

app = FastAPI()
load_dotenv()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:3001", "http://localhost:3002"],  # Allow multiple ports
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
intent_service = IntentService(
    model_path=os.path.join(BASE_DIR, "models", "intent_classifier.pkl"),
    vectorizer_path=os.path.join(BASE_DIR, "models", "vectorizer.pkl"),
    training_path=os.path.join(BASE_DIR, "data", "dataset.csv"),
)
enhancement_service = EnhancementService()
resume_store = ResumeStore(data_dir=os.path.join(BASE_DIR, "data"))
ats_service = ATSService()
job_service = JobService()
ranking_service = RankingService()
interview_service = InterviewService()
generator_service = GeneratorService(output_dir=os.path.join(BASE_DIR, "uploads"))
conversation_state = {}

@app.post("/chat")
async def chat(request: ChatRequest):
    state = conversation_state.setdefault(request.user_id, {"history": [], "interview_mode": False, "pending_question": ""})
    resume_data = resume_store.get_resume(request.user_id)
    message = request.message.strip()
    lowered = message.lower()
    state["history"].append({"role": "user", "message": message})

    if "prepare me for interview" in lowered or "start interview" in lowered:
        state["interview_mode"] = True
        questions = interview_service.generate_questions(resume_data)
        question = (questions.get("technical_questions") or ["Tell me about your most impactful project."])[0]
        state["pending_question"] = question
        reply = f"Interview mode on. First question: {question}"
        state["history"].append({"role": "assistant", "message": reply})
        return {"reply": reply, "mode": "interview", "data": resume_data}

    if state["interview_mode"] and state["pending_question"]:
        evaluation = interview_service.evaluate_answer(state["pending_question"], message)
        follow_up_bank = interview_service.generate_questions(resume_data)
        next_question = (follow_up_bank.get("behavioral_questions") or ["How do you handle ambiguity at work?"])[0]
        state["pending_question"] = next_question
        reply = f"Feedback score: {evaluation['score']}/100. {' '.join(evaluation['feedback'])} Next question: {next_question}"
        state["history"].append({"role": "assistant", "message": reply})
        return {"reply": reply, "mode": "interview", "interview_feedback": evaluation, "data": resume_data}

    intent = intent_service.classify(message)
    if intent == "unknown":
        reply = "I could not map that clearly to resume sections. Try including skills, project, education, experience, contact, languages, or hobbies context."
        state["history"].append({"role": "assistant", "message": reply})
        return {
            "reply": reply,
            "intent": intent,
            "mode": "free_text",
            "data": resume_data,
        }

    extracted = enhancement_service.extract_content(message, intent)
    enhanced = enhancement_service.enhance(extracted, intent)
    updated_resume = resume_store.upsert_section(request.user_id, intent, enhanced)
    reply = enhancement_service.conversational_reply(message, intent, enhanced, state["history"])
    state["history"].append({"role": "assistant", "message": reply})

    if len(state["history"]) > 30:
        state["history"] = state["history"][-30:]

    return {
        "reply": reply,
        "intent": intent,
        "mode": "free_text",
        "enhanced_text": enhanced,
        "data": updated_resume,
    }

@app.post("/ats-score")
async def ats_score(request: ATSRequest):
    result = ats_service.score(request.resume_data.model_dump(), request.job_description)
    return result

@app.post("/jobs")
async def get_jobs(request: JobRequest):
    matches = job_service.match_jobs(request.resume_data.model_dump(), request.job_role)
    return {"jobs": matches}


@app.post("/rank")
async def rank_resume(request: ATSRequest):
    ats = ats_service.score(request.resume_data.model_dump(), request.job_description)
    ranking = ranking_service.rank_resume(request.resume_data.model_dump(), ats["score"])
    return {"ats": ats, "ranking": ranking}


@app.post("/skill-gap")
async def skill_gap(request: ATSRequest):
    return ats_service.skill_gap(request.resume_data.model_dump(), request.job_description)


@app.post("/interview/questions")
async def interview_questions(request: InterviewRequest):
    return interview_service.generate_questions(request.resume_data.model_dump(), request.job_description)


@app.post("/interview/feedback")
async def interview_feedback(request: InterviewFeedbackRequest):
    return interview_service.evaluate_answer(request.question, request.answer)

@app.post("/generate-resume")
async def generate(request: GenerateRequest):
    file_path = generator_service.generate(request.resume_data.model_dump(), request.output_format)
    return {"file_path": file_path}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
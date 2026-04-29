from typing import Dict, List


class InterviewService:
    def generate_questions(self, resume_data: dict, job_description: str = "") -> Dict[str, List[str]]:
        skills = resume_data.get("skills", [])[:5]
        experience = [item.get("details", "") for item in resume_data.get("experience", [])[:3]]
        technical = [f"Explain a project where you used {skill} in depth." for skill in skills] or [
            "Describe a technical project and your architecture decisions."
        ]
        behavioral = [
            "Tell me about a challenging deadline and how you handled it.",
            "Describe a time you resolved conflict in a team.",
        ]
        if experience:
            behavioral.append(f"What did you learn from: {experience[0]}?")
        if job_description:
            technical.append("How does your background align with this role's requirements?")
        return {"technical_questions": technical, "behavioral_questions": behavioral}

    def evaluate_answer(self, question: str, answer: str) -> Dict[str, object]:
        score = 40
        if len(answer.split()) > 30:
            score += 25
        if any(token in answer.lower() for token in ["result", "impact", "%", "improved", "reduced"]):
            score += 20
        if any(token in answer.lower() for token in ["i", "we", "led", "built", "designed"]):
            score += 15
        score = min(score, 100)
        feedback = [
            "Use STAR format: Situation, Task, Action, Result.",
            "Add quantified impact to strengthen credibility.",
            "Keep the answer concise and role-focused.",
        ]
        if score > 80:
            feedback = ["Good structure and impact-driven response."]
        return {"question": question, "score": score, "feedback": feedback}

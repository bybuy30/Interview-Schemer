from typing import Dict


class RankingService:
    @staticmethod
    def rank_resume(resume_data: dict, ats_score: float) -> Dict[str, object]:
        completeness_checks = {
            "skills": len(resume_data.get("skills", [])) > 0,
            "projects": len(resume_data.get("projects", [])) > 0,
            "education": len(resume_data.get("education", [])) > 0,
            "experience": len(resume_data.get("experience", [])) > 0,
        }
        completeness_score = (sum(completeness_checks.values()) / len(completeness_checks)) * 100
        keyword_density = min(len(resume_data.get("skills", [])) * 6, 100)
        final_score = round((0.5 * ats_score) + (0.3 * completeness_score) + (0.2 * keyword_density), 2)

        feedback = []
        if not completeness_checks["projects"]:
            feedback.append("Add at least one project with measurable outcomes.")
        if not completeness_checks["experience"]:
            feedback.append("Include professional or internship experience bullets.")
        if len(resume_data.get("skills", [])) < 5:
            feedback.append("Add more role-specific skills to improve keyword relevance.")
        if final_score >= 80:
            feedback.append("Strong resume quality for ATS and recruiter review.")

        return {
            "resume_rank_score": final_score,
            "ats_component": ats_score,
            "completeness_component": round(completeness_score, 2),
            "keyword_component": round(keyword_density, 2),
            "feedback": feedback,
        }

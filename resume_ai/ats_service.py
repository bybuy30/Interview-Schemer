import re
from typing import Dict, List

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class ATSService:
    @staticmethod
    def _resume_text(resume_data: dict) -> str:
        sections = []
        sections.extend(resume_data.get("skills", []))
        sections.extend(resume_data.get("languages", []))
        sections.extend(resume_data.get("hobbies", []))
        contact = resume_data.get("contact", {})
        sections.extend([str(value) for value in contact.values()])
        for section in ("projects", "education", "experience"):
            sections.extend(item.get("details", "") for item in resume_data.get(section, []))
        return " ".join([segment for segment in sections if segment]).strip()

    @staticmethod
    def _keywords(text: str) -> List[str]:
        words = re.findall(r"\b[a-zA-Z][a-zA-Z\+\#]{1,}\b", text.lower())
        return sorted(set(words))

    def score(self, resume_data: dict, job_description: str) -> Dict[str, object]:
        resume_text = self._resume_text(resume_data)
        if not resume_text or not job_description.strip():
            return {
                "score": 0.0,
                "matched_keywords": [],
                "missing_keywords": self._keywords(job_description)[:30],
                "suggestions": ["Add more resume details and provide a specific job description."],
            }
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        matrix = vectorizer.fit_transform([resume_text, job_description])
        similarity = cosine_similarity(matrix[0], matrix[1])[0][0]
        score = round(float(similarity) * 100, 2)

        job_keywords = set(self._keywords(job_description))
        resume_keywords = set(self._keywords(resume_text))
        matched = sorted(job_keywords & resume_keywords)
        missing = sorted(job_keywords - resume_keywords)
        suggestions = [f"Add evidence for '{word}' in projects or experience." for word in missing[:8]]

        return {
            "score": score,
            "matched_keywords": matched[:30],
            "missing_keywords": missing[:30],
            "suggestions": suggestions,
        }

    def skill_gap(self, resume_data: dict, job_description: str) -> Dict[str, List[str]]:
        ats = self.score(resume_data, job_description)
        return {
            "missing_skills": ats["missing_keywords"][:15],
            "improvements": ats["suggestions"][:8],
        }

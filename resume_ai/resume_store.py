import json
import os
import re
from typing import Dict

from resume_ai.schemas import ResumeSchema


class ResumeStore:
    def __init__(self, data_dir: str):
        self.data_dir = data_dir
        self.memory: Dict[str, dict] = {}
        os.makedirs(self.data_dir, exist_ok=True)

    def _file_path(self, user_id: str) -> str:
        return os.path.join(self.data_dir, f"resume_{user_id}.json")

    def get_resume(self, user_id: str) -> dict:
        if user_id in self.memory:
            return self.memory[user_id]
        path = self._file_path(user_id)
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as file:
                data = json.load(file)
        else:
            data = ResumeSchema().model_dump()
        self.memory[user_id] = data
        return data

    def save_resume(self, user_id: str, resume_data: dict) -> None:
        self.memory[user_id] = resume_data
        with open(self._file_path(user_id), "w", encoding="utf-8") as file:
            json.dump(resume_data, file, indent=2)

    def upsert_section(self, user_id: str, intent: str, enhanced_text: str) -> dict:
        resume_data = self.get_resume(user_id)
        if intent in {"skills", "languages", "hobbies"}:
            if enhanced_text not in resume_data[intent]:
                resume_data[intent].append(enhanced_text)
        elif intent in {"projects", "education", "experience"}:
            resume_data[intent].append({"details": enhanced_text})
        elif intent == "contact":
            email_match = re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", enhanced_text)
            phone_match = re.search(r"\+?\d[\d\s-]{8,}\d", enhanced_text)
            if email_match:
                resume_data["contact"]["email"] = email_match.group(0)
            if phone_match:
                resume_data["contact"]["phone"] = phone_match.group(0).strip()
            if "name" in enhanced_text.lower():
                resume_data["contact"]["full_name"] = enhanced_text.split(":", 1)[-1].strip()
            if not email_match and not phone_match:
                resume_data["contact"]["details"] = enhanced_text
        self.save_resume(user_id, resume_data)
        return resume_data

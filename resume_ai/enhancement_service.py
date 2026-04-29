import json
import os
import re
from typing import Optional

from openai import OpenAI


class EnhancementService:
    def __init__(self) -> None:
        api_key = os.getenv("OPENAI_API_KEY")
        self.client: Optional[OpenAI] = OpenAI(api_key=api_key) if api_key else None

    def _rule_based_enhance(self, text: str, intent: str) -> str:
        normalized = text.strip()
        if intent == "skills":
            cleaned = re.sub(r"^my\s+skills?\s+(include|inlucde)\s+", "", normalized, flags=re.IGNORECASE)
            cleaned = re.sub(r"^i\s+know\s+", "", cleaned, flags=re.IGNORECASE)
            return cleaned.title()
        if intent == "languages":
            return normalized.title()
        if intent == "hobbies":
            return normalized.capitalize()
        if intent == "contact":
            return normalized
        if intent == "projects":
            cleaned = re.sub(r"^i\s+(built|created|developed)\s+", "", normalized, flags=re.IGNORECASE)
            return f"Developed {cleaned} with measurable impact."
        if intent == "education":
            cleaned = re.sub(r"^i\s+(also\s+)?(did|completed)\s+", "", normalized, flags=re.IGNORECASE)
            return f"Completed {cleaned}."
        if intent == "experience":
            cleaned = re.sub(r"^i\s+work(?:ed|en)?\s+in\s+", "", normalized, flags=re.IGNORECASE)
            return f"Worked in {cleaned} environment and contributed to delivery outcomes."
        return normalized.capitalize()

    def _openai_enhance(self, text: str, intent: str) -> str:
        if not self.client:
            return self._rule_based_enhance(text, intent)
        prompt = (
            "Rewrite the user input into one ATS-friendly resume bullet. "
            "Use strong action verbs, concise language, and realistic quantified impact when possible. "
            f"Section: {intent}. Input: {text}"
        )
        response = self.client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
        )
        return response.choices[0].message.content.strip()

    def enhance(self, text: str, intent: str) -> str:
        try:
            return self._openai_enhance(text, intent)
        except Exception:
            return self._rule_based_enhance(text, intent)

    def extract_content(self, text: str, intent: str) -> str:
        if not self.client:
            return text.strip()
        prompt = (
            "Extract only the core resume content from this message for the specified section. "
            "Return plain text only, no markdown. "
            f"Section: {intent}. Message: {text}"
        )
        try:
            response = self.client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
            )
            return response.choices[0].message.content.strip()
        except Exception:
            return text.strip()

    def conversational_reply(self, user_message: str, intent: str, enhanced_text: str, history: list[dict]) -> str:
        if not self.client:
            return f"Added this to {intent}: {enhanced_text}"
        context = json.dumps(history[-6:])
        prompt = (
            "You are a resume optimization assistant. Respond in 1-2 concise sentences. "
            "Acknowledge what was updated and ask one smart follow-up. "
            f"Intent: {intent}. Enhanced text: {enhanced_text}. User message: {user_message}. "
            f"Recent history: {context}"
        )
        try:
            response = self.client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.4,
            )
            return response.choices[0].message.content.strip()
        except Exception:
            return f"Added this to {intent}: {enhanced_text}"

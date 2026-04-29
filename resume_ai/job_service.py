import os
from typing import Dict, List

import requests

from resume_ai.ats_service import ATSService


class JobService:
    def __init__(self):
        self.ats_service = ATSService()
        self.app_id = os.getenv("ADZUNA_APP_ID", "")
        self.app_key = os.getenv("ADZUNA_APP_KEY", "")
        self.country = os.getenv("ADZUNA_COUNTRY", "in")

    def _fetch_jobs(self, query: str) -> List[Dict[str, object]]:
        if not self.app_id or not self.app_key:
            return []
        url = (
            f"https://api.adzuna.com/v1/api/jobs/{self.country}/search/1"
            f"?app_id={self.app_id}&app_key={self.app_key}&results_per_page=20&what={query}"
        )
        response = requests.get(url, timeout=20)
        if response.status_code != 200:
            return []
        payload = response.json()
        jobs = []
        for item in payload.get("results", []):
            description = item.get("description", "")
            title = item.get("title", "Unknown")
            company = item.get("company", {}).get("display_name", "Unknown")
            jobs.append(
                {
                    "title": title,
                    "company": company,
                    "description": description,
                    "required_skills": [],
                }
            )
        return jobs

    def match_jobs(self, resume_data: dict, job_role: str = "") -> List[Dict[str, object]]:
        query = job_role.strip() or "software engineer"
        jobs = self._fetch_jobs(query)
        ranked_jobs = []
        for job in jobs:
            ats = self.ats_service.score(resume_data, job.get("description", ""))
            job_skills = [skill.lower() for skill in job.get("required_skills", []) if skill]
            resume_skills = {skill.lower() for skill in resume_data.get("skills", [])}
            missing = [skill for skill in job_skills if skill not in resume_skills]
            ranked_jobs.append(
                {
                    "job_title": job.get("title", "Unknown"),
                    "company": job.get("company", "Unknown"),
                    "required_skills": job.get("required_skills", []),
                    "match_percentage": ats["score"],
                    "missing_skills": missing,
                }
            )
        ranked_jobs.sort(key=lambda item: item["match_percentage"], reverse=True)
        return ranked_jobs

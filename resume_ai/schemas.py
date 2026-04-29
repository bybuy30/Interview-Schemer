from typing import Dict, List
from pydantic import BaseModel, Field


class ResumeSchema(BaseModel):
    personal_info: Dict[str, str] = Field(default_factory=dict)
    contact: Dict[str, str] = Field(default_factory=dict)
    skills: List[str] = Field(default_factory=list)
    projects: List[Dict[str, str]] = Field(default_factory=list)
    education: List[Dict[str, str]] = Field(default_factory=list)
    experience: List[Dict[str, str]] = Field(default_factory=list)
    languages: List[str] = Field(default_factory=list)
    hobbies: List[str] = Field(default_factory=list)
    summary: str = ""


class ChatRequest(BaseModel):
    user_id: str
    message: str


class ATSRequest(BaseModel):
    resume_data: ResumeSchema
    job_description: str


class JobRequest(BaseModel):
    resume_data: ResumeSchema
    job_role: str = ""


class GenerateRequest(BaseModel):
    resume_data: ResumeSchema
    template: str = "modern"
    output_format: str = "pdf"


class InterviewRequest(BaseModel):
    resume_data: ResumeSchema
    job_description: str = ""


class InterviewFeedbackRequest(BaseModel):
    question: str
    answer: str

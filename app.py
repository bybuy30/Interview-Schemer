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
    decide_response_type,
    enhance_text_ml,
    enhance_extracted_entities,
    generate_response,
    generate_interview_questions as generate_interview_questions_ml,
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
            --bg-1: #0f0a1f;
            --bg-2: #161126;
            --panel: #171128;
            --panel-2: #1d1730;
            --panel-3: #120d22;
            --line: rgba(255, 255, 255, 0.10);
            --line-strong: #6a4cff;
            --text: #f4f1fb;
            --muted: #b7b1cb;
            --accent: #6a4cff;
            --accent-2: #5a3fe0;
            --accent-3: #2a2343;
            --success: #69d6a3;
            --danger: #ff7a8e;
        }
        * { box-sizing: border-box; }
        html, body { min-height: 100%; }
        body {
            margin: 0;
            font-family: "Rasmus Andersson", "IBM Plex Sans", "Segoe UI", sans-serif;
            color: var(--text);
            background-color: var(--bg-1);
        }
        button, input, select, textarea {
            font: inherit;
        }
        .shell {
            min-height: 100vh;
            padding: 22px;
        }
        .top-pills {
            display: grid;
            grid-template-columns: repeat(5, minmax(0, 1fr));
            gap: 14px;
            margin-bottom: 18px;
        }
        .pill {
            min-height: 82px;
            border-radius: 999px;
            border: 1px solid var(--line);
            background-color: var(--panel-2);
            display: flex;
            align-items: center;
            justify-content: center;
            padding: 12px 18px;
        }
        .pill-stat {
            text-align: center;
        }
        .pill-label {
            color: var(--muted);
            font-size: 0.82rem;
            letter-spacing: 0.02em;
            margin-bottom: 6px;
        }
        .pill-value {
            font-size: 1.25rem;
            font-weight: 700;
        }
        .pill-action {
            cursor: pointer;
            color: var(--text);
            transition: transform 0.2s ease, background-color 0.2s ease, border-color 0.2s ease;
        }
        .pill-action:hover {
            background-color: #20193a;
            border-color: var(--line-strong);
        }
        .workspace {
            display: grid;
            grid-template-columns: minmax(320px, 0.86fr) minmax(420px, 1.14fr);
            gap: 18px;
            min-height: calc(100vh - 144px);
        }
        .panel {
            border-radius: 34px;
            border: 1px solid var(--line);
            background-color: var(--panel);
        }
        .chat-panel {
            padding: 28px;
            display: flex;
            flex-direction: column;
            min-height: 0;
        }
        .chat-brand {
            display: flex;
            flex-direction: column;
            align-items: center;
            text-align: center;
            padding-bottom: 24px;
        }
        .brand-orb {
            width: 98px;
            height: 98px;
            border-radius: 50%;
            border: 1px solid var(--line);
            background-color: var(--accent);
            margin-bottom: 16px;
        }
        .chat-brand h1 {
            margin: 0;
            font-size: clamp(1.8rem, 3vw, 2.8rem);
            letter-spacing: -0.04em;
        }
        .chat-brand p {
            margin: 10px 0 0;
            max-width: 28rem;
            color: var(--muted);
            line-height: 1.6;
            font-size: 0.96rem;
        }
        .messages {
            flex: 1;
            min-height: 0;
            overflow-y: auto;
            padding-right: 6px;
            display: flex;
            flex-direction: column;
            gap: 12px;
        }
        .messages::-webkit-scrollbar,
        .content-scroll::-webkit-scrollbar,
        .code-block::-webkit-scrollbar {
            width: 8px;
        }
        .messages::-webkit-scrollbar-thumb,
        .content-scroll::-webkit-scrollbar-thumb,
        .code-block::-webkit-scrollbar-thumb {
            background: rgba(216, 76, 255, 0.26);
            border-radius: 999px;
        }
        .message {
            display: flex;
        }
        .message.user {
            justify-content: flex-end;
        }
        .message.assistant {
            justify-content: flex-start;
        }
        .bubble {
            max-width: 86%;
            padding: 14px 16px;
            border-radius: 22px;
            line-height: 1.55;
            white-space: pre-wrap;
            border: 1px solid transparent;
        }
        .message.user .bubble {
            background-color: #6a4cff;
            color: white;
        }
        .message.assistant .bubble {
            background-color: #221b35;
            border-color: rgba(255, 255, 255, 0.08);
        }
        .composer {
            display: grid;
            grid-template-columns: 1fr 120px;
            gap: 12px;
            margin-top: 18px;
        }
        .composer textarea,
        .field,
        .builder-input,
        .builder-textarea {
            width: 100%;
            border: 1px solid rgba(255,255,255,0.10);
            border-radius: 18px;
            background-color: #1b1530;
            color: var(--text);
            padding: 14px 16px;
            outline: none;
            transition: border-color 0.2s ease, background-color 0.2s ease;
        }
        .composer textarea:focus,
        .field:focus,
        .builder-input:focus,
        .builder-textarea:focus,
        select.field:focus {
            border-color: var(--line-strong);
            background-color: #21193a;
        }
        .composer textarea {
            min-height: 78px;
            max-height: 220px;
            resize: vertical;
        }
        .send-btn,
        .ghost-btn,
        .apply-btn,
        .builder-action {
            border: 1px solid var(--accent);
            border-radius: 8px;
            background-color: var(--accent);
            color: white;
            cursor: pointer;
            transition: transform 0.2s ease, background-color 0.2s ease, border-color 0.2s ease;
        }
        .send-btn:hover,
        .ghost-btn:hover,
        .apply-btn:hover,
        .builder-action:hover {
            background-color: var(--accent-2);
            border-color: var(--accent-2);
        }
        .send-btn {
            padding: 0 12px;
            min-height: 78px;
            font-weight: 700;
            letter-spacing: 0.03em;
        }
        .send-btn:disabled {
            opacity: 0.65;
            cursor: wait;
        }
        .status {
            min-height: 22px;
            color: var(--muted);
            margin-top: 10px;
            font-size: 0.9rem;
        }
        .content-panel {
            padding: 22px;
            display: flex;
            flex-direction: column;
            min-height: 0;
        }
        .tabs {
            display: flex;
            flex-wrap: wrap;
            gap: 10px;
            margin-bottom: 18px;
        }
        .tab-btn {
            border: 1px solid var(--accent);
            border-radius: 999px;
            padding: 12px 16px;
            background-color: transparent;
            color: var(--muted);
            cursor: pointer;
            transition: background-color 0.2s ease, color 0.2s ease, transform 0.2s ease;
        }
        .tab-btn:hover,
        .tab-btn.active {
            color: var(--text);
            border-color: var(--accent);
            background-color: var(--accent);
        }
        .content-shell {
            flex: 1;
            min-height: 0;
            border-radius: 28px;
            border: 1px solid var(--line);
            background-color: var(--panel-3);
            padding: 22px;
        }
        .tab-panel {
            display: none;
            height: 100%;
        }
        .tab-panel.active {
            display: block;
        }
        .content-scroll {
            height: 100%;
            overflow-y: auto;
            padding-right: 4px;
        }
        .section-title {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 12px;
            margin-bottom: 18px;
        }
        .section-title h2,
        .section-title h3,
        .card-title {
            margin: 0;
            font-size: 1.2rem;
        }
        .section-title p,
        .subtle {
            margin: 6px 0 0;
            color: var(--muted);
            line-height: 1.55;
            font-size: 0.92rem;
        }
        .analysis-grid,
        .dashboard-grid {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 16px;
        }
        .glass-card,
        .job-card,
        .question-card,
        .builder-card {
            border-radius: 22px;
            border: 1px solid rgba(255,255,255,0.10);
            background-color: #1a142c;
            padding: 18px;
        }
        .metric-ring {
            width: 154px;
            height: 154px;
            margin: 8px auto 14px;
            border-radius: 50%;
            display: grid;
            place-items: center;
            background-color: #1d1730;
            border: 10px solid rgba(255,255,255,0.08);
        }
        .metric-ring::before {
            content: "";
            width: 116px;
            height: 116px;
            border-radius: 50%;
            background-color: #140f24;
            border: 1px solid rgba(255,255,255,0.08);
        }
        .metric-ring span {
            position: absolute;
            font-size: 1.65rem;
            font-weight: 700;
        }
        .progress-group {
            display: grid;
            gap: 14px;
        }
        .progress-item {
            display: grid;
            gap: 6px;
        }
        .progress-label {
            display: flex;
            align-items: center;
            justify-content: space-between;
            font-size: 0.9rem;
            color: var(--muted);
        }
        .progress-bar {
            height: 10px;
            border-radius: 999px;
            background: rgba(255,255,255,0.06);
            overflow: hidden;
        }
        .progress-bar span {
            display: block;
            height: 100%;
            border-radius: 999px;
            background-color: var(--accent);
        }
        .skill-bars {
            display: grid;
            gap: 12px;
        }
        .skill-row {
            display: grid;
            grid-template-columns: 120px 1fr 48px;
            gap: 10px;
            align-items: center;
        }
        .skill-name {
            color: var(--text);
            font-size: 0.9rem;
        }
        .skill-track {
            height: 10px;
            border-radius: 999px;
            background: rgba(255,255,255,0.06);
            overflow: hidden;
        }
        .skill-track span {
            display: block;
            height: 100%;
            border-radius: 999px;
            background-color: var(--success);
        }
        .skill-count {
            color: var(--muted);
            text-align: right;
            font-size: 0.86rem;
        }
        .chips,
        .tag-list {
            display: flex;
            flex-wrap: wrap;
            gap: 10px;
        }
        .chip,
        .tag {
            border-radius: 999px;
            border: 1px solid rgba(255,255,255,0.10);
            background-color: #201938;
            padding: 8px 12px;
            color: var(--text);
            font-size: 0.86rem;
        }
        .suggestion-list,
        .question-list {
            margin: 0;
            padding-left: 18px;
            color: var(--text);
            line-height: 1.7;
        }
        .job-grid {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 16px;
        }
        .job-card {
            display: grid;
            gap: 12px;
            transition: transform 0.2s ease, border-color 0.2s ease, background-color 0.2s ease;
        }
        .job-card:hover {
            transform: translateY(-2px);
            border-color: var(--accent);
            background-color: #211a36;
        }
        .job-card h3,
        .question-card h3 {
            margin: 0;
            font-size: 1.08rem;
        }
        .job-company {
            color: var(--success);
            font-size: 0.9rem;
        }
        .job-copy {
            color: var(--muted);
            line-height: 1.6;
            font-size: 0.9rem;
            display: -webkit-box;
            -webkit-box-orient: vertical;
            overflow: hidden;
            -webkit-line-clamp: 3;
        }
        .job-meta {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 10px;
        }
        .score-pill {
            border-radius: 999px;
            padding: 6px 10px;
            background-color: #241d3b;
            color: var(--muted);
            font-size: 0.82rem;
        }
        .apply-btn,
        .ghost-btn,
        .builder-action {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            min-height: 42px;
            padding: 0 14px;
            text-decoration: none;
        }
        .ghost-btn {
            background-color: transparent;
            color: var(--text);
        }
        .question-groups {
            display: grid;
            gap: 16px;
        }
        .builder-layout {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 16px;
        }
        .builder-card {
            display: grid;
            gap: 12px;
        }
        .builder-card.full {
            grid-column: 1 / -1;
        }
        .builder-stack {
            display: grid;
            gap: 10px;
        }
        .builder-item {
            border-radius: 16px;
            border: 1px solid rgba(255,255,255,0.10);
            background-color: #1d1732;
            padding: 12px;
        }
        .builder-item h4 {
            margin: 0 0 6px;
            font-size: 0.96rem;
        }
        .builder-item p {
            margin: 0;
            color: var(--muted);
            line-height: 1.55;
            font-size: 0.88rem;
        }
        .code-block {
            margin: 0;
            height: 100%;
            overflow: auto;
            border-radius: 22px;
            border: 1px solid rgba(255,255,255,0.10);
            background-color: #120d21;
            color: #e9deff;
            padding: 22px;
            line-height: 1.6;
            font-size: 0.9rem;
        }
        .empty-state {
            border-radius: 22px;
            border: 1px dashed rgba(255,255,255,0.12);
            padding: 20px;
            color: var(--muted);
            text-align: center;
            background-color: #181228;
        }
        .hidden-file-label {
            display: inline-flex;
            align-items: center;
            gap: 10px;
            cursor: pointer;
        }
        .hidden-file-label input {
            display: none;
        }
        .file-chip {
            border-radius: 999px;
            border: 1px solid rgba(255,255,255,0.10);
            background-color: #1c1630;
            padding: 10px 14px;
            color: var(--muted);
        }
        @media (max-width: 1240px) {
            .top-pills {
                grid-template-columns: repeat(3, minmax(0, 1fr));
            }
            .job-grid,
            .analysis-grid,
            .dashboard-grid,
            .builder-layout {
                grid-template-columns: 1fr;
            }
        }
        @media (max-width: 980px) {
            .workspace {
                grid-template-columns: 1fr;
            }
            .top-pills {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
            .shell {
                padding: 16px;
            }
            .content-shell,
            .chat-panel {
                min-height: auto;
            }
        }
        @media (max-width: 640px) {
            .top-pills {
                grid-template-columns: 1fr;
            }
            .composer {
                grid-template-columns: 1fr;
            }
            .send-btn {
                min-height: 56px;
            }
        }
    </style>
</head>
<body>
    <div class="shell">
        <section class="top-pills">
            <div class="pill"><div class="pill-stat"><div class="pill-label">Conversation Memory</div><div class="pill-value" id="memoryCount">{{ history|length }} turns</div></div></div>
            <div class="pill"><div class="pill-stat"><div class="pill-label">Skills Captured</div><div class="pill-value" id="skillCount">{{ resume.skills|length }}</div></div></div>
            <div class="pill"><div class="pill-stat"><div class="pill-label">Experience Entries</div><div class="pill-value" id="experienceCount">{{ resume.experience|length }}</div></div></div>
            <div class="pill"><div class="pill-stat"><div class="pill-label">Projects Captured</div><div class="pill-value" id="projectCount">{{ resume.projects|length }}</div></div></div>
            <button class="pill pill-action" type="button" id="clearChatButton"><div class="pill-stat"><div class="pill-label">Session Control</div><div class="pill-value">Clear Chat</div></div></button>
        </section>

        <section class="workspace">
            <aside class="panel chat-panel">
                <div class="chat-brand">
                    <div class="brand-orb" aria-hidden="true"></div>
                    <h1>AI Resume Platform</h1>
                    <p>Talk naturally about your background. The assistant extracts structured resume data, sharpens your story, and updates every workspace tab in real time.</p>
                </div>
                <div class="messages" id="messages"></div>
                <form id="chatForm" class="composer">
                    <textarea id="messageInput" placeholder="Example: I worked as a backend developer at a fintech startup and built Python APIs with Flask and PostgreSQL."></textarea>
                    <button class="send-btn" id="sendButton" type="submit">SEND</button>
                </form>
                <div class="status" id="statusText"></div>
            </aside>

            <section class="panel content-panel">
                <div class="tabs">
                    <button class="tab-btn active" data-tab="tab-analyzer">Resume Analyzer</button>
                    <button class="tab-btn" data-tab="tab-builder">Resume Builder</button>
                    <button class="tab-btn" data-tab="tab-dashboard">Dashboard</button>
                    <button class="tab-btn" data-tab="tab-jobs">Job Search</button>
                    <button class="tab-btn" data-tab="tab-interview">Interview Schemer</button>
                    <button class="tab-btn" data-tab="tab-json">Live Resume JSON</button>
                </div>

                <div class="content-shell">
                    <div id="tab-analyzer" class="tab-panel active">
                        <div class="content-scroll">
                            <div class="section-title">
                                <div>
                                    <h2>Resume Analyzer</h2>
                                    <p>Upload a resume to get ATS insights, missing skills, and improvement suggestions.</p>
                                </div>
                            </div>
                            <div class="glass-card" style="margin-bottom: 16px;">
                                <form id="analyzerForm" class="analysis-grid">
                                    <select class="field" id="categoryInput" name="category"></select>
                                    <select class="field" id="roleInput" name="role"></select>
                                    <label class="hidden-file-label">
                                        <input type="file" id="resumeFileInput" name="resume" accept=".pdf,.docx">
                                        <span class="file-chip" id="resumeFileName">Choose PDF or DOCX resume</span>
                                    </label>
                                    <button class="ghost-btn" type="submit">Analyze Resume</button>
                                </form>
                            </div>
                            <div class="analysis-grid">
                                <div class="glass-card">
                                    <h3 class="card-title">ATS Score</h3>
                                    <div class="metric-ring" id="atsRing"><span id="atsRingValue">0%</span></div>
                                    <p class="subtle" id="atsHeadline">Upload a resume to populate ATS scoring.</p>
                                </div>
                                <div class="glass-card">
                                    <h3 class="card-title">Keyword Match</h3>
                                    <div class="progress-group">
                                        <div class="progress-item">
                                            <div class="progress-label"><span>Keyword Match</span><span id="keywordMatchValue">0%</span></div>
                                            <div class="progress-bar"><span id="keywordMatchBar" style="width:0%"></span></div>
                                        </div>
                                        <div class="progress-item">
                                            <div class="progress-label"><span>Format Score</span><span id="formatScoreValue">0%</span></div>
                                            <div class="progress-bar"><span id="formatScoreBar" style="width:0%"></span></div>
                                        </div>
                                        <div class="progress-item">
                                            <div class="progress-label"><span>Section Score</span><span id="sectionScoreValue">0%</span></div>
                                            <div class="progress-bar"><span id="sectionScoreBar" style="width:0%"></span></div>
                                        </div>
                                    </div>
                                </div>
                                <div class="glass-card">
                                    <h3 class="card-title">Missing Skills</h3>
                                    <div class="chips" id="missingSkillsList">
                                        <span class="chip">No analysis yet</span>
                                    </div>
                                </div>
                                <div class="glass-card">
                                    <h3 class="card-title">Suggestions</h3>
                                    <ul class="suggestion-list" id="analyzerSuggestions">
                                        <li>Run an analysis to receive targeted suggestions.</li>
                                    </ul>
                                </div>
                            </div>
                        </div>
                    </div>

                    <div id="tab-builder" class="tab-panel">
                        <div class="content-scroll">
                            <div class="section-title">
                                <div>
                                    <h2>Resume Builder</h2>
                                    <p>The builder stays in sync with the chat. Edit your core details and download a DOCX whenever you're ready.</p>
                                </div>
                                <button class="builder-action" type="button" id="downloadResumeBtn">Generate Resume DOCX</button>
                            </div>
                            <div class="builder-layout">
                                <div class="builder-card">
                                    <h3 class="card-title">Personal Info</h3>
                                    <input class="builder-input" id="builderName" placeholder="Full name">
                                    <input class="builder-input" id="builderEmail" placeholder="Email">
                                    <input class="builder-input" id="builderPhone" placeholder="Phone">
                                </div>
                                <div class="builder-card">
                                    <h3 class="card-title">Summary</h3>
                                    <textarea class="builder-textarea" id="builderSummary" rows="7" placeholder="Professional summary"></textarea>
                                </div>
                                <div class="builder-card full">
                                    <h3 class="card-title">Skills</h3>
                                    <div class="tag-list" id="builderSkills"></div>
                                </div>
                                <div class="builder-card">
                                    <h3 class="card-title">Experience</h3>
                                    <div class="builder-stack" id="builderExperience"></div>
                                </div>
                                <div class="builder-card">
                                    <h3 class="card-title">Projects</h3>
                                    <div class="builder-stack" id="builderProjects"></div>
                                </div>
                                <div class="builder-card full">
                                    <h3 class="card-title">Education</h3>
                                    <div class="builder-stack" id="builderEducation"></div>
                                </div>
                            </div>
                        </div>
                    </div>

                    <div id="tab-dashboard" class="tab-panel">
                        <div class="content-scroll">
                            <div class="section-title">
                                <div>
                                    <h2>Dashboard</h2>
                                    <p>A live overview of ATS momentum, skills density, resume completeness, and keyword readiness.</p>
                                </div>
                            </div>
                            <div class="dashboard-grid">
                                <div class="glass-card">
                                    <h3 class="card-title">ATS Performance</h3>
                                    <div class="metric-ring" id="dashboardAtsRing"><span id="dashboardAtsValue">0%</span></div>
                                    <p class="subtle" id="dashboardAtsCopy">ATS scoring will update after analysis.</p>
                                </div>
                                <div class="glass-card">
                                    <h3 class="card-title">Resume Completeness</h3>
                                    <div class="progress-group" id="completenessBars"></div>
                                </div>
                                <div class="glass-card">
                                    <h3 class="card-title">Skills Distribution</h3>
                                    <div class="skill-bars" id="skillsDistribution"></div>
                                </div>
                                <div class="glass-card">
                                    <h3 class="card-title">Keyword Match</h3>
                                    <div class="progress-group">
                                        <div class="progress-item">
                                            <div class="progress-label"><span>Keyword Match Score</span><span id="dashboardKeywordValue">0%</span></div>
                                            <div class="progress-bar"><span id="dashboardKeywordBar" style="width:0%"></span></div>
                                        </div>
                                        <div class="progress-item">
                                            <div class="progress-label"><span>Captured Skills</span><span id="dashboardSkillsValue">0</span></div>
                                            <div class="progress-bar"><span id="dashboardSkillsBar" style="width:0%"></span></div>
                                        </div>
                                        <div class="progress-item">
                                            <div class="progress-label"><span>Project Coverage</span><span id="dashboardProjectsValue">0</span></div>
                                            <div class="progress-bar"><span id="dashboardProjectsBar" style="width:0%"></span></div>
                                        </div>
                                    </div>
                                </div>
                            </div>
                        </div>
                    </div>

                    <div id="tab-jobs" class="tab-panel">
                        <div class="content-scroll">
                            <div class="section-title">
                                <div>
                                    <h2>Job Search</h2>
                                    <p>Top matching roles inferred from your skills, experience, and current resume direction.</p>
                                </div>
                                <button class="ghost-btn" id="refreshJobsBtn" type="button">Refresh Jobs</button>
                            </div>
                            <div class="job-grid" id="jobsGrid"></div>
                        </div>
                    </div>

                    <div id="tab-interview" class="tab-panel">
                        <div class="content-scroll">
                            <div class="section-title">
                                <div>
                                    <h2>Interview Questions</h2>
                                    <p>Role-based, project-based, and skill-based questions generated from your live resume context.</p>
                                </div>
                                <button class="ghost-btn" id="refreshInterviewBtn" type="button">Generate Questions</button>
                            </div>
                            <div class="question-groups" id="interviewGroups"></div>
                        </div>
                    </div>

                    <div id="tab-json" class="tab-panel">
                        <div class="content-scroll">
                            <div class="section-title">
                                <div>
                                    <h2>Live Resume JSON</h2>
                                    <p>The only place raw structured JSON is shown.</p>
                                </div>
                            </div>
                            <pre class="code-block" id="resumeJson"></pre>
                        </div>
                    </div>
                </div>
            </section>
        </section>
    </div>

    <script>
        const initialMessages = {{ history|tojson }};
        let resumeData = {{ resume|tojson }};
        let dashboardData = {{ dashboard_data|tojson }};
        let analysisState = {{ analysis_data|tojson }};
        let jobsState = [];
        let interviewState = [];
        const jobRoles = {{ job_roles|tojson }};

        const messagesEl = document.getElementById("messages");
        const resumeEl = document.getElementById("resumeJson");
        const formEl = document.getElementById("chatForm");
        const inputEl = document.getElementById("messageInput");
        const sendButtonEl = document.getElementById("sendButton");
        const statusEl = document.getElementById("statusText");
        const clearChatButtonEl = document.getElementById("clearChatButton");
        const categoryInput = document.getElementById("categoryInput");
        const roleInput = document.getElementById("roleInput");
        const resumeFileInput = document.getElementById("resumeFileInput");
        const resumeFileName = document.getElementById("resumeFileName");

        function setRingProgress(id, value, labelId = null) {
            const element = document.getElementById(id);
            if (element) {
                element.style.setProperty("--ring-progress", `${Math.max(0, Math.min(100, value))}%`);
            }
            if (labelId) {
                const label = document.getElementById(labelId);
                if (label) {
                    label.textContent = `${Math.round(value)}%`;
                }
            }
        }

        function setBar(id, value, labelId = null, suffix = "%") {
            const bar = document.getElementById(id);
            if (bar) {
                bar.style.width = `${Math.max(0, Math.min(100, value))}%`;
            }
            if (labelId) {
                const label = document.getElementById(labelId);
                if (label) {
                    label.textContent = `${Math.round(value)}${suffix}`;
                }
            }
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

        function renderTopStats(historyLength = initialMessages.length) {
            document.getElementById("memoryCount").textContent = `${historyLength} turns`;
            document.getElementById("skillCount").textContent = (resumeData.skills || []).length;
            document.getElementById("experienceCount").textContent = (resumeData.experience || []).length;
            document.getElementById("projectCount").textContent = (resumeData.projects || []).length;
        }

        function renderResumeJson() {
            resumeEl.textContent = JSON.stringify(resumeData, null, 2);
        }

        function renderBuilder() {
            const personalInfo = resumeData.personal_info || {};
            document.getElementById("builderName").value = personalInfo.full_name || "";
            document.getElementById("builderEmail").value = personalInfo.email || "";
            document.getElementById("builderPhone").value = personalInfo.phone || "";
            document.getElementById("builderSummary").value = resumeData.summary || "";

            const skillsEl = document.getElementById("builderSkills");
            const experienceEl = document.getElementById("builderExperience");
            const projectsEl = document.getElementById("builderProjects");
            const educationEl = document.getElementById("builderEducation");

            skillsEl.innerHTML = (resumeData.skills || []).length
                ? (resumeData.skills || []).map((skill) => `<span class="tag">${skill}</span>`).join("")
                : `<div class="empty-state">Skills extracted from chat will appear here.</div>`;

            experienceEl.innerHTML = (resumeData.experience || []).length
                ? (resumeData.experience || []).map((item) => `
                    <div class="builder-item">
                        <h4>${item.role || "Experience Entry"}${item.company ? ` · ${item.company}` : ""}</h4>
                        <p>${item.description || "No description yet."}</p>
                    </div>
                `).join("")
                : `<div class="empty-state">Experience captured from chat will appear here.</div>`;

            projectsEl.innerHTML = (resumeData.projects || []).length
                ? (resumeData.projects || []).map((item) => `
                    <div class="builder-item">
                        <h4>${item.name || "Project"}</h4>
                        <p>${item.description || "No description yet."}</p>
                        <div class="tag-list">${(item.technologies || []).map((tech) => `<span class="tag">${tech}</span>`).join("")}</div>
                    </div>
                `).join("")
                : `<div class="empty-state">Projects captured from chat will appear here.</div>`;

            educationEl.innerHTML = (resumeData.education || []).length
                ? (resumeData.education || []).map((item) => `
                    <div class="builder-item">
                        <h4>${item.degree || "Education Entry"}</h4>
                        <p>${[item.college, item.year].filter(Boolean).join(" · ") || "More details needed."}</p>
                    </div>
                `).join("")
                : `<div class="empty-state">Education details captured from chat will appear here.</div>`;
        }

        function renderAnalyzer() {
            const atsScore = analysisState && analysisState.ats_score ? analysisState.ats_score : 0;
            const keywordMatch = analysisState && analysisState.keyword_match ? analysisState.keyword_match.score || 0 : 0;
            const formatScore = analysisState && analysisState.format_score ? analysisState.format_score : 0;
            const sectionScore = analysisState && analysisState.section_score ? analysisState.section_score : 0;
            const missingSkills = analysisState && analysisState.keyword_match ? (analysisState.keyword_match.missing_skills || []) : [];
            const suggestionBuckets = [
                ...(analysisState.contact_suggestions || []),
                ...(analysisState.summary_suggestions || []),
                ...(analysisState.skills_suggestions || []),
                ...(analysisState.experience_suggestions || []),
                ...(analysisState.education_suggestions || []),
                ...(analysisState.format_suggestions || []),
                ...(analysisState.suggestions || []),
            ].filter(Boolean);

            setRingProgress("atsRing", atsScore, "atsRingValue");
            setBar("keywordMatchBar", keywordMatch, "keywordMatchValue");
            setBar("formatScoreBar", formatScore, "formatScoreValue");
            setBar("sectionScoreBar", sectionScore, "sectionScoreValue");

            document.getElementById("atsHeadline").textContent = atsScore
                ? `Your current ATS score is ${Math.round(atsScore)}%.`
                : "Upload a resume to populate ATS scoring.";

            document.getElementById("missingSkillsList").innerHTML = missingSkills.length
                ? missingSkills.map((skill) => `<span class="chip">${skill}</span>`).join("")
                : `<span class="chip">No missing skills detected yet</span>`;

            document.getElementById("analyzerSuggestions").innerHTML = suggestionBuckets.length
                ? suggestionBuckets.slice(0, 8).map((item) => `<li>${item}</li>`).join("")
                : `<li>Run an analysis to receive targeted suggestions.</li>`;
        }

        function renderDashboard() {
            const ats = analysisState && analysisState.ats_score ? analysisState.ats_score : dashboardData.avg_ats_score || 0;
            const keyword = analysisState && analysisState.keyword_match ? analysisState.keyword_match.score || 0 : 0;
            const skillsCount = (resumeData.skills || []).length;
            const projectCount = (resumeData.projects || []).length;
            const completeness = [
                { label: "Skills", value: skillsCount ? 100 : 0 },
                { label: "Experience", value: (resumeData.experience || []).length ? 100 : 0 },
                { label: "Projects", value: projectCount ? 100 : 0 },
                { label: "Education", value: (resumeData.education || []).length ? 100 : 0 },
                { label: "Summary", value: resumeData.summary ? 100 : 0 }
            ];

            setRingProgress("dashboardAtsRing", ats, "dashboardAtsValue");
            document.getElementById("dashboardAtsCopy").textContent = ats
                ? `Your workspace is tracking a ${Math.round(ats)}% ATS benchmark.`
                : "Chat and analysis will start populating ATS guidance here.";

            const completenessBars = document.getElementById("completenessBars");
            completenessBars.innerHTML = completeness.map((item) => `
                <div class="progress-item">
                    <div class="progress-label"><span>${item.label}</span><span>${item.value}%</span></div>
                    <div class="progress-bar"><span style="width:${item.value}%"></span></div>
                </div>
            `).join("");

            const skillsSource = dashboardData.skill_distribution && Object.keys(dashboardData.skill_distribution).length
                ? dashboardData.skill_distribution
                : Object.fromEntries((resumeData.skills || []).slice(0, 8).map((skill, index) => [skill, Math.max(1, 8 - index)]));
            const skillsRows = Object.entries(skillsSource).slice(0, 6);
            const maxCount = skillsRows.length ? Math.max(...skillsRows.map(([, value]) => Number(value) || 1)) : 1;
            document.getElementById("skillsDistribution").innerHTML = skillsRows.length
                ? skillsRows.map(([skill, count]) => `
                    <div class="skill-row">
                        <div class="skill-name">${skill}</div>
                        <div class="skill-track"><span style="width:${((Number(count) || 1) / maxCount) * 100}%"></span></div>
                        <div class="skill-count">${count}</div>
                    </div>
                `).join("")
                : `<div class="empty-state">Skills captured from chat will create the distribution chart.</div>`;

            setBar("dashboardKeywordBar", keyword, "dashboardKeywordValue");
            setBar("dashboardSkillsBar", Math.min(100, skillsCount * 12), "dashboardSkillsValue", "");
            setBar("dashboardProjectsBar", Math.min(100, projectCount * 25), "dashboardProjectsValue", "");
            document.getElementById("dashboardSkillsValue").textContent = skillsCount;
            document.getElementById("dashboardProjectsValue").textContent = projectCount;
        }

        function renderJobs() {
            const grid = document.getElementById("jobsGrid");
            if (!jobsState.length) {
                grid.innerHTML = `<div class="empty-state">Job cards will appear here once your resume has enough signal to infer role and skills.</div>`;
                return;
            }
            grid.innerHTML = jobsState.map((job) => `
                <article class="job-card">
                    <div>
                        <h3>${job.title || "Role"}</h3>
                        <div class="job-company">${job.company || "Company unavailable"}</div>
                    </div>
                    <div class="job-copy">${job.description || "No description available."}</div>
                    <div class="job-meta">
                        <span class="score-pill">${job.similarity_score || 0}% match</span>
                        <a class="apply-btn" href="${job.url || "#"}" target="_blank" rel="noreferrer">Apply</a>
                    </div>
                </article>
            `).join("");
        }

        function renderInterview() {
            const container = document.getElementById("interviewGroups");
            if (!interviewState.length) {
                container.innerHTML = `<div class="empty-state">Generate interview questions after building a little more resume context.</div>`;
                return;
            }
            const grouped = {
                "Role-Based Questions": interviewState.slice(0, 3),
                "Project-Based Questions": interviewState.slice(3, 5),
                "Skill-Based Questions": interviewState.slice(5)
            };
            container.innerHTML = Object.entries(grouped).map(([title, questions]) => `
                <section class="question-card">
                    <h3>${title}</h3>
                    <ol class="question-list">
                        ${questions.map((question) => `<li>${question}</li>`).join("")}
                    </ol>
                </section>
            `).join("");
        }

        function renderAll(historyLength = initialMessages.length) {
            renderTopStats(historyLength);
            renderResumeJson();
            renderBuilder();
            renderAnalyzer();
            renderDashboard();
            renderJobs();
            renderInterview();
        }

        function switchTab(tabId) {
            document.querySelectorAll(".tab-btn").forEach((btn) => btn.classList.toggle("active", btn.dataset.tab === tabId));
            document.querySelectorAll(".tab-panel").forEach((panel) => panel.classList.toggle("active", panel.id === tabId));
        }

        function populateAnalyzerSelectors() {
            const categories = Object.keys(jobRoles || {});
            categoryInput.innerHTML = categories.map((category) => `<option value="${category}">${category}</option>`).join("");
            function renderRoles() {
                const currentCategory = categoryInput.value;
                const roles = Object.keys((jobRoles && jobRoles[currentCategory]) || {});
                roleInput.innerHTML = roles.map((role) => `<option value="${role}">${role}</option>`).join("");
            }
            categoryInput.addEventListener("change", renderRoles);
            renderRoles();
        }

        async function loadDashboard() {
            const response = await fetch("/dashboard/data");
            const data = await response.json();
            dashboardData = data || {};
            renderDashboard();
        }

        async function clearChat() {
            const response = await fetch("/chat/reset", { method: "POST" });
            if (response.ok) {
                window.location.reload();
            }
        }

        document.querySelectorAll(".tab-btn").forEach((btn) => {
            btn.addEventListener("click", () => switchTab(btn.dataset.tab));
        });

        resumeFileInput.addEventListener("change", () => {
            resumeFileName.textContent = resumeFileInput.files.length ? resumeFileInput.files[0].name : "Choose PDF or DOCX resume";
        });

        formEl.addEventListener("submit", async (event) => {
            event.preventDefault();
            const message = inputEl.value.trim();
            if (!message) {
                return;
            }

            appendMessage("user", message);
            inputEl.value = "";
            sendButtonEl.disabled = true;
            statusEl.textContent = "Thinking...";

            try {
                const response = await fetch("/chat", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ message, role: roleInput.value })
                });
                const data = await response.json();
                if (!response.ok) {
                    throw new Error(data.message || "Something went wrong.");
                }
                appendMessage("assistant", data.reply);
                resumeData = data.resume || resumeData;
                jobsState = data.jobs || [];
                interviewState = data.interview_questions || [];
                renderAll(data.history_length || messagesEl.children.length);
                statusEl.textContent = data.extracted_data && Object.keys(data.extracted_data).length
                    ? "Structured resume data updated."
                    : "Conversation stored without changing resume data.";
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
            jobsState = data.jobs || [];
            renderJobs();
        });

        document.getElementById("refreshInterviewBtn").addEventListener("click", async () => {
            const response = await fetch("/interview/questions");
            const data = await response.json();
            interviewState = data.interview_questions || [];
            renderInterview();
        });

        document.getElementById("analyzerForm").addEventListener("submit", async (event) => {
            event.preventDefault();
            const formData = new FormData(event.target);
            const response = await fetch("/analyzer", { method: "POST", body: formData });
            const data = await response.json();
            if (data.status === "success") {
                analysisState = data.analysis || {};
                statusEl.textContent = "Resume analysis complete.";
                renderAnalyzer();
                renderDashboard();
                switchTab("tab-analyzer");
            } else {
                statusEl.textContent = data.message || "Resume analysis failed.";
            }
        });

        document.getElementById("downloadResumeBtn").addEventListener("click", async () => {
            const personalInfo = resumeData.personal_info || {};
            const payload = {
                name: document.getElementById("builderName").value || personalInfo.full_name || "Candidate",
                email: document.getElementById("builderEmail").value || personalInfo.email || "candidate@example.com",
                phone: document.getElementById("builderPhone").value || personalInfo.phone || "0000000000",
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
            const link = document.createElement("a");
            link.href = url;
            link.download = "resume.docx";
            link.click();
            URL.revokeObjectURL(url);
            statusEl.textContent = "Resume downloaded.";
        });

        document.getElementById("builderName").addEventListener("input", (event) => {
            resumeData.personal_info = resumeData.personal_info || {};
            resumeData.personal_info.full_name = event.target.value;
            renderResumeJson();
        });
        document.getElementById("builderEmail").addEventListener("input", (event) => {
            resumeData.personal_info = resumeData.personal_info || {};
            resumeData.personal_info.email = event.target.value;
            renderResumeJson();
        });
        document.getElementById("builderPhone").addEventListener("input", (event) => {
            resumeData.personal_info = resumeData.personal_info || {};
            resumeData.personal_info.phone = event.target.value;
            renderResumeJson();
        });
        document.getElementById("builderSummary").addEventListener("input", (event) => {
            resumeData.summary = event.target.value;
            renderResumeJson();
        });

        renderHistory();
        populateAnalyzerSelectors();
        renderAll(initialMessages.length);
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
    questions, used_gemini = generate_interview_questions_ml(
        resume_data,
        role,
        history,
        session.get("gemini_calls", 0)
    )
    if used_gemini:
        session["gemini_calls"] = session.get("gemini_calls", 0) + 1
    return questions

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
        dashboard_data=build_dashboard_data(),
        analysis_data=session.get("analytics_data", {})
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
        session.setdefault("gemini_calls", 0)

        intent = predict_intent(user_input)
        history = session["history"]
        history.append({"role": "user", "content": user_input})
        ml_text = enhance_text_ml(user_input)
        extracted_data = extract_resume_entities(user_input, intent)
        enhanced_data = enhance_extracted_entities(extracted_data, intent)
        updated_resume = update_resume(session["resume_data"], intent, enhanced_data)
        session["resume_data"] = updated_resume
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
            jobs = fetch_and_rank_jobs(resume_text, job_title)[:5]

        response_type = decide_response_type(intent, user_input)
        if wants_interview_prep:
            role = data.get("role") or infer_job_title(updated_resume)
            interview_questions, used_gemini_for_questions = generate_interview_questions_ml(
                updated_resume,
                role,
                history,
                session.get("gemini_calls", 0)
            )
            if used_gemini_for_questions:
                session["gemini_calls"] = session.get("gemini_calls", 0) + 1
            reply, used_gemini_for_reply = generate_response(
                user_input,
                "interview",
                updated_resume,
                history=history,
                gemini_calls=session.get("gemini_calls", 0),
                jobs=jobs,
                extracted_data=extracted_data,
                enhanced_data=enhanced_data
            )
            if used_gemini_for_reply:
                session["gemini_calls"] = session.get("gemini_calls", 0) + 1
        else:
            reply, used_gemini_for_reply = generate_response(
                user_input,
                intent,
                updated_resume,
                history=history,
                gemini_calls=session.get("gemini_calls", 0),
                jobs=jobs,
                extracted_data=extracted_data,
                enhanced_data=enhanced_data
            )
            if used_gemini_for_reply:
                session["gemini_calls"] = session.get("gemini_calls", 0) + 1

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
            "jobs": jobs,
            "interview_questions": interview_questions,
            "extracted_data": extracted_data,
            "enhanced_data": enhanced_data,
            "ml_text": ml_text,
            "history_length": len(session["history"]),
            "response_type": response_type,
            "gemini_calls": session.get("gemini_calls", 0)
        })
    except Exception as e:
        return jsonify({"message": str(e)}), 500


@app.route('/chat/reset', methods=['POST'])
def reset_chat():
    session["history"] = []
    session["resume_data"] = get_default_chat_resume()
    session["gemini_calls"] = 0
    session.modified = True
    return jsonify({"status": "success"})

@app.route('/interview_prep', methods=['GET'])
def interview_prep():
    role = request.args.get('role', 'Software Engineer')
    session.setdefault("resume_data", get_default_chat_resume())
    session.setdefault("history", [])
    session.setdefault("gemini_calls", 0)
    questions, used_gemini = generate_interview_questions_ml(
        session["resume_data"],
        role,
        session["history"],
        session.get("gemini_calls", 0)
    )
    if used_gemini:
        session["gemini_calls"] = session.get("gemini_calls", 0) + 1
        session.modified = True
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

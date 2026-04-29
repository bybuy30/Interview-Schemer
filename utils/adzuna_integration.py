import os
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from dotenv import load_dotenv

load_dotenv()

ADZUNA_APP_ID = os.getenv("ADZUNA_APP_ID", "")
ADZUNA_APP_KEY = os.getenv("ADZUNA_APP_KEY", "")

def fetch_adzuna_jobs(job_title, location="us"):
    """
    Fetch jobs from Adzuna API. Returns mock jobs if API keys are missing.
    """
    if not ADZUNA_APP_ID or not ADZUNA_APP_KEY:
        print("Adzuna credentials missing, using mock jobs.")
        return [
            {
                "title": f"Senior {job_title}",
                "company": "Tech Corp",
                "description": f"We are looking for an experienced {job_title} with strong skills in Python, React, and cloud architecture.",
                "url": "https://example.com/job1"
            },
            {
                "title": f"Junior {job_title}",
                "company": "Startup Inc",
                "description": "Looking for a motivated individual to learn and grow. Basic programming skills required.",
                "url": "https://example.com/job2"
            },
            {
                "title": f"Lead {job_title}",
                "company": "Global Enterprise",
                "description": f"Lead a team of engineers. Must have extensive experience in building scalable systems and managing teams as a {job_title}.",
                "url": "https://example.com/job3"
            }
        ]

    # Real Adzuna API call
    try:
        url = f"https://api.adzuna.com/v1/api/jobs/{location}/search/1"
        params = {
            "app_id": ADZUNA_APP_ID,
            "app_key": ADZUNA_APP_KEY,
            "results_per_page": 10,
            "what": job_title
        }
        
        response = requests.get(url, params=params)
        response.raise_for_status()
        data = response.json()
        
        jobs = []
        for result in data.get("results", []):
            jobs.append({
                "title": result.get("title"),
                "company": result.get("company", {}).get("display_name"),
                "description": result.get("description"),
                "url": result.get("redirect_url")
            })
        return jobs
    except Exception as e:
        print(f"Error fetching from Adzuna: {e}")
        return []

def fetch_and_rank_jobs(resume_text, job_title, location="us"):
    """
    Fetches jobs and ranks them using TF-IDF and Cosine Similarity against the resume text.
    """
    jobs = fetch_adzuna_jobs(job_title, location)
    
    if not jobs or not resume_text:
        return jobs

    # Combine all job descriptions with the resume for vectorization
    descriptions = [job["description"] for job in jobs]
    texts_to_vectorize = [resume_text] + descriptions
    
    vectorizer = TfidfVectorizer(stop_words='english')
    try:
        tfidf_matrix = vectorizer.fit_transform(texts_to_vectorize)
        
        # Calculate cosine similarity between resume (index 0) and jobs (index 1 to N)
        cosine_similarities = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:]).flatten()
        
        # Add scores to jobs
        for i, job in enumerate(jobs):
            job["similarity_score"] = round(float(cosine_similarities[i]) * 100, 2)
            
        # Rank jobs by similarity score descending
        ranked_jobs = sorted(jobs, key=lambda x: x["similarity_score"], reverse=True)
        return ranked_jobs
    except Exception as e:
        print(f"Error ranking jobs: {e}")
        return jobs

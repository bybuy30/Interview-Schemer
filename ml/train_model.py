import os
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

def train_intent_model():
    # Expanded training set for better intent accuracy.
    data = [
        # skills
        ("I know python, java, and c++", "skills"),
        ("I am skilled in react and nodejs", "skills"),
        ("I learned python during college", "skills"),
        ("I have experience in machine learning", "skills"),
        ("My strongest skill is backend development", "skills"),
        ("I am good at data analysis with pandas", "skills"),
        ("I use docker and kubernetes at work", "skills"),
        ("I work with SQL and PostgreSQL daily", "skills"),
        ("I am comfortable with Flask and FastAPI", "skills"),
        ("I can build REST APIs", "skills"),
        ("I have strong problem-solving skills", "skills"),
        ("I know html css javascript", "skills"),
        ("I am proficient in Git and GitHub", "skills"),
        ("I do cloud deployments on AWS", "skills"),
        ("I am good with Power BI and Excel", "skills"),
        ("I can automate tasks with Python scripts", "skills"),
        ("I have hands-on experience with TensorFlow", "skills"),
        ("I can write clean object oriented code", "skills"),
        ("I know prompt engineering for LLM apps", "skills"),
        ("I have knowledge of cybersecurity basics", "skills"),

        # projects
        ("Built a website using django", "projects"),
        ("Developed an e-commerce platform", "projects"),
        ("I created a resume analyzer web app", "projects"),
        ("I made a chatbot using OpenAI API", "projects"),
        ("I developed a portfolio website", "projects"),
        ("I built a library management system", "projects"),
        ("I worked on a fraud detection project", "projects"),
        ("I created a mobile app for fitness tracking", "projects"),
        ("I completed a sentiment analysis project", "projects"),
        ("I built an attendance management system", "projects"),
        ("I launched a dashboard for HR analytics", "projects"),
        ("I developed a blog platform with authentication", "projects"),
        ("I made an inventory management project", "projects"),
        ("I built a recommendation engine", "projects"),
        ("I made a college event portal", "projects"),

        # education
        ("Graduated from MIT with a degree in Computer Science", "education"),
        ("Completed my B.Tech in 2022", "education"),
        ("I studied at XYZ University", "education"),
        ("I completed my masters in data science", "education"),
        ("I did my schooling from Delhi Public School", "education"),
        ("I earned a bachelor's in information technology", "education"),
        ("My CGPA is 8.9 from Anna University", "education"),
        ("I finished MCA in 2023", "education"),
        ("I have a diploma in software engineering", "education"),
        ("I completed a certification in cloud computing", "education"),
        ("I pursued BSc Mathematics", "education"),
        ("I graduated in electronics and communication", "education"),

        # experience
        ("Worked as a software engineer at Google for 2 years", "experience"),
        ("I was a marketing intern last summer", "experience"),
        ("I worked at Infosys as a data analyst", "experience"),
        ("I have 3 years of experience in web development", "experience"),
        ("I interned at a startup for six months", "experience"),
        ("I managed a team of five developers", "experience"),
        ("I worked as a product manager", "experience"),
        ("I handled client communication and delivery", "experience"),
        ("I worked in customer support for one year", "experience"),
        ("I served as a research assistant in college", "experience"),
        ("I have freelancing experience in UI design", "experience"),
        ("I worked on ETL pipelines in my previous role", "experience"),
        ("I was responsible for code reviews and mentoring", "experience"),
        ("I worked remotely with international teams", "experience"),
        ("I contributed to production deployment and monitoring", "experience"),

        # languages
        ("I speak English and Spanish fluently", "languages"),
        ("My native language is French", "languages"),
        ("I can speak Hindi and Urdu", "languages"),
        ("I am fluent in German", "languages"),
        ("I know basic Japanese", "languages"),
        ("I can communicate in Tamil and English", "languages"),
        ("I understand conversational Arabic", "languages"),
        ("I can read and write in Bengali", "languages"),

        # hobbies
        ("I enjoy playing guitar and hiking", "hobbies"),
        ("My hobbies include reading and painting", "hobbies"),
        ("I enjoy football and chess", "hobbies"),
        ("I like traveling on weekends", "hobbies"),
        ("I spend time on photography", "hobbies"),
        ("I enjoy volunteering and mentoring students", "hobbies"),
        ("My hobbies are swimming and cycling", "hobbies"),
        ("I love cooking and gardening", "hobbies"),

        # contact
        ("You can reach me at john@example.com", "contact"),
        ("My phone number is 123-456-7890", "contact"),
        ("My email is bilal.dev@gmail.com", "contact"),
        ("Contact me at +1 555 111 2222", "contact"),
        ("Here is my linkedin linkedin.com/in/john-doe", "contact"),
        ("You can call me on 9876543210", "contact"),
        ("My github is github.com/johndoe", "contact"),
        ("My contact details are in the header", "contact"),

        # summary / career goal
        ("I am a passionate software developer looking for backend roles", "summary"),
        ("Experienced data scientist with expertise in NLP and ML", "summary"),
        ("I am seeking opportunities in product analytics", "summary"),
        ("Results-driven engineer with 4 years in fintech", "summary"),
        ("Motivated graduate aiming for entry-level developer jobs", "summary"),
        ("I want to work in AI research", "summary"),
        ("I am a detail-oriented QA engineer", "summary"),
        ("I am a full stack developer focused on scalable web apps", "summary")
    ]
    
    texts = [item[0] for item in data]
    labels = [item[1] for item in data]
    
    vectorizer = TfidfVectorizer()
    X = vectorizer.fit_transform(texts)
    
    model = LogisticRegression()
    model.fit(X, labels)
    
    os.makedirs(os.path.dirname(os.path.abspath(__file__)), exist_ok=True)
    
    with open(os.path.join(os.path.dirname(__file__), 'vectorizer.pkl'), 'wb') as f:
        pickle.dump(vectorizer, f)
        
    with open(os.path.join(os.path.dirname(__file__), 'model.pkl'), 'wb') as f:
        pickle.dump(model, f)
        
    print("Model and vectorizer trained and saved successfully.")

if __name__ == "__main__":
    train_intent_model()

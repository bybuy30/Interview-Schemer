import React, { useState } from 'react';

const API_BASE = 'http://localhost:8000';

function App() {
  const [userId] = useState('user1');
  const [chatInput, setChatInput] = useState('');
  const [jobDescription, setJobDescription] = useState('');
  const [jobRole, setJobRole] = useState('');
  const [messages, setMessages] = useState([]);
  const [resumeData, setResumeData] = useState({
    personal_info: {},
    contact: {},
    skills: [],
    projects: [],
    education: [],
    experience: [],
    languages: [],
    hobbies: []
  });
  const [atsResult, setAtsResult] = useState(null);
  const [jobs, setJobs] = useState([]);
  const [rankResult, setRankResult] = useState(null);

  const post = async (path, body) => {
    const response = await fetch(`${API_BASE}${path}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body)
    });
    return response.json();
  };

  const sendMessage = async () => {
    if (!chatInput.trim()) return;
    setMessages(prev => [...prev, { sender: 'user', text: chatInput }]);
    const data = await post('/chat', { user_id: userId, message: chatInput });
    setMessages(prev => [...prev, { sender: 'bot', text: data.reply }]);
    if (data.data) setResumeData(data.data);
    setChatInput('');
  };

  const runATS = async () => {
    const data = await post('/ats-score', { resume_data: resumeData, job_description: jobDescription });
    setAtsResult(data);
  };

  const runJobs = async () => {
    const data = await post('/jobs', { resume_data: resumeData, job_role: jobRole });
    setJobs(data.jobs || []);
  };

  const runRanking = async () => {
    const data = await post('/rank', { resume_data: resumeData, job_description: jobDescription });
    setRankResult(data);
  };

  const generateResume = async (outputFormat) => {
    const data = await post('/generate-resume', { resume_data: resumeData, output_format: outputFormat, template: 'modern' });
    setMessages(prev => [...prev, { sender: 'bot', text: `Resume generated: ${data.file_path}` }]);
  };

  return (
    <div style={{ fontFamily: 'Arial', padding: 20, maxWidth: 1100, margin: '0 auto' }}>
      <h1>AI Resume Optimization Platform</h1>
      <p>Chat -> AI understanding -> enhancement -> ATS -> job matching -> ranking</p>

      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 16 }}>
        <section style={{ border: '1px solid #ddd', padding: 12 }}>
          <h2>Conversational Chatbot</h2>
          <div style={{ height: 220, overflowY: 'auto', background: '#fafafa', padding: 10 }}>
            {messages.map((msg, idx) => (
              <p key={idx} style={{ color: msg.sender === 'user' ? '#1e40af' : '#065f46' }}>
                {msg.sender === 'user' ? 'You: ' : 'Bot: '}{msg.text}
              </p>
            ))}
          </div>
          <input value={chatInput} onChange={(e) => setChatInput(e.target.value)} placeholder="Say anything (e.g., worked at startup, prepare me for interview...)" style={{ width: '75%' }} />
          <button onClick={sendMessage}>Send</button>
        </section>

        <section style={{ border: '1px solid #ddd', padding: 12 }}>
          <h2>Resume Data (Structured JSON)</h2>
          <pre style={{ height: 220, overflowY: 'auto', background: '#f6f6f6', padding: 10 }}>
            {JSON.stringify(resumeData, null, 2)}
          </pre>
          <button onClick={() => generateResume('pdf')}>Generate PDF</button>
          <button onClick={() => generateResume('latex')} style={{ marginLeft: 8 }}>Generate LaTeX</button>
        </section>
      </div>

      <section style={{ border: '1px solid #ddd', marginTop: 16, padding: 12 }}>
        <h2>ATS + Ranking + Skill Gap</h2>
        <textarea value={jobDescription} onChange={(e) => setJobDescription(e.target.value)} rows={4} style={{ width: '100%' }} placeholder="Paste job description here..." />
        <button onClick={runATS}>Run ATS</button>
        <button onClick={runRanking} style={{ marginLeft: 8 }}>Run Ranking</button>
        {atsResult && <pre>{JSON.stringify(atsResult, null, 2)}</pre>}
        {rankResult && <pre>{JSON.stringify(rankResult, null, 2)}</pre>}
      </section>

      <section style={{ border: '1px solid #ddd', marginTop: 16, padding: 12 }}>
        <h2>Job Matching</h2>
        <input value={jobRole} onChange={(e) => setJobRole(e.target.value)} placeholder="Optional job role filter" />
        <button onClick={runJobs} style={{ marginLeft: 8 }}>Match Jobs</button>
        <pre>{JSON.stringify(jobs, null, 2)}</pre>
      </section>

    </div>
  );
}

export default App;
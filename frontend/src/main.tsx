import React, { useEffect, useState } from 'react';
import { createRoot } from 'react-dom/client';
import './style.css';

type Dataset = { id: string; status: string; rows: number; labels: string };
const API = import.meta.env.VITE_API_BASE_URL ?? 'http://127.0.0.1:8000';

function App() {
  const [dataset, setDataset] = useState<Dataset | null>(null);
  const [error, setError] = useState('');
  useEffect(() => { fetch(`${API}/v1/datasets`).then(r => r.json()).then(d => setDataset(d[0])).catch(() => setError('API unavailable')); }, []);
  return <main><header><span className="mark">GS</span><div><h1>GraphShield-AI</h1><p>Explainable financial graph intelligence workstation</p></div><span className="badge">RESEARCH / SIMULATION</span></header>
    <section className="hero"><div><p className="eyebrow">SECURITY OVERVIEW</p><h2>Investigate transaction risk with temporal evidence.</h2><p className="muted">Recommendations are not findings of criminal conduct. Historical replay and synthetic data are clearly labelled.</p></div><div className="status"><span className="dot"/> {dataset?.status ?? (error || 'loading')}<small>{dataset ? `${dataset.rows.toLocaleString()} fixture events` : ''}</small></div></section>
    <section className="grid">{['Transaction Intelligence','Graph Explorer','Fraud Investigation','Model Arena','Explainability Studio','Analyst Review Center'].map((title, i) => <article key={title}><span className="num">0{i+1}</span><h3>{title}</h3><p>{i === 1 ? 'Bounded neighborhood exploration with time-aware graph context.' : 'API-backed workspace available in local research mode.'}</p><button>Open workspace →</button></article>)}</section>
    <footer>GraphShield-AI · local only · no bank connections · model availability is explicit</footer></main>;
}
createRoot(document.getElementById('root')!).render(<React.StrictMode><App /></React.StrictMode>);

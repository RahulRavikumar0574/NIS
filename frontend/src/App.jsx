import React, { useState, useEffect } from 'react';
import { Shield, Activity, Users, FileBarChart, Lock, Unlock, AlertTriangle, AlertCircle, CheckCircle2, Copy, Check } from 'lucide-react';
import './index.css';

export default function App() {
  const [activeTab, setActiveTab] = useState('dashboard');
  const [dashData, setDashData] = useState([]);
  const [modelsData, setModelsData] = useState({ models: [], best_model: null });
  
  return (
    <>
      {/* Dynamic Animated Background */}
      <div className="bg-effects">
        <div className="blob blob-1"></div>
        <div className="blob blob-2"></div>
        <div className="blob blob-3"></div>
        <div className="noise"></div>
      </div>

      <nav className="navbar">
        <div className="logo-container">
          <div style={{ position: 'relative' }}>
            <div style={{ position: 'absolute', inset: 0, background: '#4f46e5', filter: 'blur(8px)', opacity: 0.5 }}></div>
             <Shield size={32} color="#818cf8" style={{ position: 'relative', zIndex: 10 }} />
          </div>
          <h1 className="logo-text">Nexus<span className="logo-highlight">Sight</span> NIS</h1>
        </div>
        <div className="nav-tabs">
          <NavButton active={activeTab === 'dashboard'} onClick={() => setActiveTab('dashboard')} icon={<Activity size={18} />} label="Dashboard" />
          <NavButton active={activeTab === 'models'} onClick={() => setActiveTab('models')} icon={<FileBarChart size={18} />} label="Model Comparison" />
          <NavButton active={activeTab === 'admin'} onClick={() => setActiveTab('admin')} icon={<Users size={18} />} label="Admin Panel" />
        </div>
      </nav>

      <main className="main-content">
        {activeTab === 'dashboard' && <Dashboard data={dashData} setData={setDashData} />}
        {activeTab === 'models' && <ModelComparison data={modelsData} setData={setModelsData} />}
        {activeTab === 'admin' && <AdminPanel />}
      </main>
    </>
  );
}

function NavButton({ active, onClick, icon, label }) {
  return (
    <button onClick={onClick} className={`nav-btn ${active ? 'active' : ''}`}>
      {icon}
      {label}
    </button>
  );
}

function Dashboard({ data, setData }) {
  useEffect(() => {
    const fetchDashboard = async () => {
      try {
        const res = await fetch("http://localhost:8000/api/dashboard");
        if (res.ok) {
           const json = await res.json();
           setData(json);
        }
      } catch (err) {
        console.error(err);
      }
    };
    
    fetchDashboard();
    const int = setInterval(fetchDashboard, 2000);
    return () => clearInterval(int);
  }, [setData]);

  return (
    <div className="animate-fade-in">
      <div className="page-header">
        <div>
          <h2 className="title">Live Threat Activity</h2>
          <p className="subtitle">Monitoring incoming log streams and detecting anomalies in real-time.</p>
        </div>
        <div className="badge low" style={{ borderRadius: '2rem' }}>
           <div style={{ width: '8px', height: '8px', borderRadius: '50%', background: 'currentColor', animation: 'fadeIn 1s infinite alternate' }}></div>
           System Active
        </div>
      </div>

      <div className="panel animate-fade-in">
        <table className="data-table">
          <thead>
            <tr>
              <th>Encrypted User ID</th>
              <th>Risk Score</th>
              <th>Risk Level</th>
              <th>Masquerading</th>
              <th>Status & Reasons</th>
            </tr>
          </thead>
          <tbody>
            {data.length === 0 ? (
               <tr>
                 <td colSpan="5" className="text-center" style={{ padding: '3rem' }}>
                    <Activity size={32} className="spinner mb-2" style={{ color: 'rgba(129, 140, 248, 0.5)', display: 'inline-block' }} />
                    <div className="text-gray-500">Waiting for log stream baseline to construct normal profiles (min 50 events)...</div>
                 </td>
               </tr>
            ) : data.map((row, i) => (
              <tr key={i}>
                <td>
                  <UserIdCell id={row.user_id} />
                </td>
                <td>
                  <div className="flex items-center">
                    <span className="font-medium text-lg" style={{ width: '60px' }}>{row.risk_score.toFixed(3)}</span>
                    <div className="risk-bar-container">
                      <div 
                        className={`risk-bar ${row.level === 'HIGH' ? 'bg-high' : row.level === 'MEDIUM' ? 'bg-medium' : 'bg-low'}`}
                        style={{ width: `${Math.min(100, row.risk_score * 100)}%` }}
                      />
                    </div>
                  </div>
                </td>
                <td>
                   <RiskBadge level={row.level} />
                </td>
                <td>
                  {row.is_masquerade ? (
                     <span className="badge high">
                       <AlertTriangle size={12} /> True
                     </span>
                  ) : (
                     <span className="text-gray-500 text-sm">False</span>
                  )}
                </td>
                <td>
                  <div style={{ display: 'flex', flexDirection: 'column', gap: '0.25rem' }}>
                    <span className={`text-sm font-semibold ${row.status.includes('ALERT') ? 'text-high' : 'text-low'}`}>
                      {row.status}
                    </span>
                    {row.reasons && row.reasons.length > 0 && (
                      <div className="text-xs text-gray-500" title={row.reasons.join(', ')} style={{ maxWidth: '250px', whiteSpace: 'nowrap', overflow: 'hidden', textOverflow: 'ellipsis' }}>
                        {row.reasons[0]}
                      </div>
                    )}
                  </div>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function RiskBadge({ level }) {
  const icons = {
    HIGH: <AlertCircle size={14} />,
    MEDIUM: <AlertTriangle size={14} />,
    LOW: <CheckCircle2 size={14} />
  };

  return (
    <span className={`badge ${level.toLowerCase()}`}>
      {icons[level]}
      {level}
    </span>
  );
}

function UserIdCell({ id }) {
  const [copied, setCopied] = useState(false);
  const copy = () => {
    navigator.clipboard.writeText(id);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };
  return (
    <div className="font-mono text-sm flex items-center gap-2" style={{ color: '#d1d5db', cursor: 'pointer' }} onClick={copy} title="Click to copy full hash">
      <Lock size={14} className="text-gray-500" />
      {id.substring(0, 16)}...
      {copied ? <Check size={14} className="text-green-400" /> : <Copy size={14} className="text-gray-500 hover:text-white transition-colors" />}
    </div>
  );
}

function ModelComparison({ data, setData }) {
  useEffect(() => {
    const fetchModels = async () => {
      try {
        const res = await fetch("http://localhost:8000/api/models");
        if (res.ok) {
           const json = await res.json();
           setData(json);
        }
      } catch (err) {
        console.error(err);
      }
    };
    
    fetchModels();
    const int = setInterval(fetchModels, 5000);
    return () => clearInterval(int);
  }, [setData]);

  return (
    <div className="animate-fade-in">
      <div className="page-header mb-8">
        <div>
          <h2 className="title">Algorithm Evaluation</h2>
          <p className="subtitle">Comparing multiple unsupervised anomaly detection models using variance × stability.</p>
        </div>
      </div>

      {data.best_model && (
        <div className="panel" style={{ padding: '1.5rem', marginBottom: '2rem', display: 'flex', justifyContent: 'space-between', alignItems: 'center', borderColor: 'var(--primary-glow)', background: 'rgba(79, 70, 229, 0.05)', boxShadow: '0 0 30px rgba(79,70,229,0.1)' }}>
          <div>
            <h3 style={{ color: '#818cf8', fontSize: '0.875rem', textTransform: 'uppercase', letterSpacing: '1px', marginBottom: '0.25rem', display: 'flex', alignItems: 'center', gap: '0.5rem', fontWeight: 600 }}>
              <CheckCircle2 size={16} /> Selected Model
            </h3>
            <p className="font-bold text-2xl" style={{ textTransform: 'capitalize' }}>{data.best_model.replace(/_/g, ' ')}</p>
          </div>
          <p className="text-sm text-gray-400" style={{ maxWidth: '400px', textAlign: 'right', lineHeight: 1.5 }}>
            This model was automatically selected because it exhibits the most consistent separation of behavioral patterns in the current log stream.
          </p>
        </div>
      )}

      <div className="models-grid mb-8">
         {data.models.map((m, i) => (
            <div key={i} className={`model-card ${m.selected ? 'selected' : ''}`}>
               {m.selected && <div className="selected-badge">Active</div>}
               <h4 className="font-bold text-lg mb-4" style={{ textTransform: 'capitalize', height: '2.5rem' }}>{m.model_name.replace(/_/g, ' ')}</h4>
               <div className="mb-4">
                 <div className="metric-row"><span className="metric-label">Avg Score</span><span className="metric-value">{m.avg_score.toFixed(3)}</span></div>
                 <div className="metric-row"><span className="metric-label">Variance</span><span className="metric-value">{m.variance.toFixed(4)}</span></div>
                 <div className="metric-row"><span className="metric-label">Stability</span><span className="metric-value">{m.stability.toFixed(3)}</span></div>
               </div>
               <div style={{ paddingTop: '1rem', borderTop: '1px solid rgba(255,255,255,0.1)', display: 'flex', justifyContent: 'space-between', alignItems: 'flex-end' }}>
                 <span style={{ fontSize: '0.75rem', color: 'var(--text-secondary)', textTransform: 'uppercase', letterSpacing: '0.1em', fontWeight: 600 }}>Final Score</span>
                 <span className="font-bold text-xl" style={{ color: m.selected ? '#818cf8' : '#d1d5db' }}>{m.score.toFixed(4)}</span>
               </div>
            </div>
         ))}
      </div>
      
      {data.models.length === 0 && (
         <div className="panel" style={{ padding: '4rem', textAlign: 'center' }}>
           <p className="text-gray-500">Wait for log events to train the models...</p>
         </div>
      )}
    </div>
  );
}

function AdminPanel() {
  const [encId, setEncId] = useState('');
  const [pwd, setPwd] = useState('');
  const [res, setRes] = useState(null);
  const [err, setErr] = useState('');
  const [loading, setLoading] = useState(false);

  const handleDecrypt = async (e) => {
    e.preventDefault();
    setErr('');
    setRes(null);
    setLoading(true);
    
    try {
      const response = await fetch("http://localhost:8000/api/admin/decrypt", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ encrypted_id: encId, password: pwd })
      });
      
      const json = await response.json();
      if (response.ok) {
        setRes(json.user_id);
      } else {
         setErr(json.detail || "Authentication Failed");
      }
    } catch (e) {
       setErr("Server connection failed");
    } finally {
       setLoading(false);
    }
  };

  return (
    <div className="animate-fade-in admin-container">
      <div className="admin-header">
        <div className="admin-icon">
          <Shield size={32} />
        </div>
        <h2 className="title mb-2">Controlled De-anonymization</h2>
        <p className="text-gray-400">Strictly authorized personnel only. End-to-end identity resolution protocol.</p>
      </div>

      <div className="admin-panel-card">
        <form onSubmit={handleDecrypt}>
          <div className="form-group">
             <label className="form-label">Encrypted Hash Token</label>
             <div className="input-container">
               <Lock className="input-icon" size={16} />
               <input 
                 value={encId}
                 onChange={e => setEncId(e.target.value)}
                 className="form-input" 
                 placeholder="Paste the user_id from the dashboard..."
                 required
               />
             </div>
          </div>
          <div className="form-group">
             <label className="form-label">Analyst Credential</label>
             <div className="input-container">
               <Shield className="input-icon" size={16} />
               <input 
                 type="password"
                 value={pwd}
                 onChange={e => setPwd(e.target.value)}
                 className="form-input"
                 placeholder="••••••••"
                 required
               />
             </div>
          </div>
          <button type="submit" className="submit-btn" disabled={loading}>
             {loading ? <Activity size={20} className="spinner" /> : <Unlock size={20} />}
             Decrypt Identity
          </button>
        </form>

        {err && (
          <div className="alert error animate-fade-in">
             <AlertTriangle size={20} style={{ flexShrink: 0, marginTop: '2px' }} />
             <div>
               <p className="font-semibold text-sm">Decryption Failed</p>
               <p className="text-xs" style={{ opacity: 0.8, marginTop: '4px' }}>{err}</p>
             </div>
          </div>
        )}

        {res && (
          <div className="alert success animate-fade-in">
             <p style={{ fontSize: '0.75rem', fontWeight: 600, opacity: 0.8, textTransform: 'uppercase', letterSpacing: '1px', marginBottom: '0.5rem' }}>Exposed Real Identity</p>
             <p className="font-bold text-2xl tracking-tight">{res}</p>
          </div>
        )}
      </div>
      
      <div style={{ textAlign: 'center', opacity: 0.5, marginTop: '2rem', transition: 'opacity 0.2s', cursor: 'default' }} onMouseOver={e => e.currentTarget.style.opacity = '1'} onMouseOut={e => e.currentTarget.style.opacity = '0.5'}>
        <p className="text-xs">Access to this panel requires Analyst-level authorization.</p>
        <p className="text-xs">All decryption events are permanently audited.</p>
      </div>
    </div>
  );
}

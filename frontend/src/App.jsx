import { useState, useEffect, useCallback } from 'react';
import './App.css';
import ChatInterface from './components/ChatInterface';
import PDFUpload from './components/PDFUpload';

const API_URL = import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000';
const SESSION_STORAGE_KEY = 'qalbai_session_id';

function App() {
  const [sessionId, setSessionId] = useState(null);
  const [documentName, setDocumentName] = useState(null);
  const [isIndexing, setIsIndexing] = useState(false);
  const [backendConnected, setBackendConnected] = useState(false);
  const [sessionNotice, setSessionNotice] = useState('');

  const createNewSession = useCallback(async () => {
    const response = await fetch(`${API_URL}/session`, { method: 'POST' });
    if (!response.ok) {
      throw new Error('Failed to create session');
    }
    const data = await response.json();
    sessionStorage.setItem(SESSION_STORAGE_KEY, data.session_id);
    setSessionId(data.session_id);
    setDocumentName(null);
    setBackendConnected(true);
    return data.session_id;
  }, []);

  const initSession = useCallback(async () => {
    try {
      const savedId = sessionStorage.getItem(SESSION_STORAGE_KEY);
      if (savedId) {
        const statusResp = await fetch(`${API_URL}/status`, {
          headers: { 'X-Session-Id': savedId },
        });
        if (statusResp.ok) {
          const statusData = await statusResp.json();
          setSessionId(savedId);
          setDocumentName(statusData.has_index ? (statusData.document_name || 'PDF') : null);
          setBackendConnected(true);
          setSessionNotice('');
          return;
        }
        sessionStorage.removeItem(SESSION_STORAGE_KEY);
      }

      await createNewSession();
      setSessionNotice('');
    } catch (e) {
      console.warn('Backend not reachable on startup', e);
      setBackendConnected(false);
      setSessionNotice('تعذر الاتصال بالخادم حالياً.');
    }
  }, [createNewSession]);

  useEffect(() => {
    initSession();
  }, [initSession]);

  const handleSessionExpired = useCallback(async () => {
    sessionStorage.removeItem(SESSION_STORAGE_KEY);
    setDocumentName(null);
    try {
      await createNewSession();
      setSessionNotice('انتهت صلاحية الجلسة السابقة وتم بدء جلسة جديدة.');
    } catch {
      setSessionId(null);
      setBackendConnected(false);
      setSessionNotice('تعذر تجديد الجلسة. تحقق من الاتصال بالخادم.');
    }
  }, [createNewSession]);

  return (
    <div className="virela-app" dir="rtl">
      {/* SIDEBAR - RIGHT SIDE */}
      <aside className="sidebar">
        <div className="logo-area">
          <div className="logo-dot"></div>
          <span>QalbAI</span>
        </div>

        <PDFUpload
          sessionId={sessionId}
          ensureSession={createNewSession}
          onUploadSuccess={(docName) => {
            setDocumentName(docName);
            setSessionNotice('');
          }}
          onSessionExpired={handleSessionExpired}
          setIsIndexing={setIsIndexing}
        />

        <div className="status-panel">
          <p className="status-label">حالة النظام:</p>
          <div className={`ekg-line ${isIndexing ? 'active' : ''}`}></div>
          <p className={`connection-status ${backendConnected ? '' : 'offline'}`}>
            {backendConnected ? '● متصل بـ Groq' : '● غير متصل بالخادم'}
          </p>
          <p className={`upload-status ${documentName ? 'ready' : 'waiting'}`}>
            {documentName ? `● تم تحميل الملف (${documentName})` : '● لم يتم تحميل PDF بعد'}
          </p>
          {sessionNotice && <p className="session-notice">{sessionNotice}</p>}
          {!backendConnected && (
            <button type="button" className="retry-btn" onClick={initSession}>
              إعادة المحاولة
            </button>
          )}
        </div>
      </aside>

      {/* MAIN CHAT - LEFT SIDE */}
      <main className="chat-container">
        <ChatInterface
          sessionId={sessionId}
          hasDocument={Boolean(documentName)}
          onSessionExpired={handleSessionExpired}
        />
      </main>
    </div>
  );
}

export default App;

/* eslint-disable react/prop-types */
import { useState } from 'react';

const API_URL = import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000';

const formatExcerpt = (text, maxLen = 170) => {
  if (!text) return '';
  const cleaned = text.trim();
  if (cleaned.length <= maxLen) return cleaned;
  return `${cleaned.slice(0, maxLen).trim()}...`;
};

const ChatInterface = ({ sessionId, hasDocument, onSessionExpired }) => {
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState('');
  const [isThinking, setIsThinking] = useState(false);

  const canAsk = Boolean(sessionId && hasDocument && !isThinking);

  const handleSendMessage = async () => {
    const trimmed = input.trim();
    if (!trimmed || !canAsk) return;

    const history = messages.slice(-4).map((msg) => ({
      role: msg.role,
      content: msg.content,
    }));
    const userMsg = { role: 'user', content: trimmed };
    setMessages((prev) => [...prev, userMsg]);
    setInput('');
    setIsThinking(true);

    try {
      const response = await fetch(`${API_URL}/ask`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'X-Session-Id': sessionId,
        },
        body: JSON.stringify({ question: trimmed, history }),
      });

      let data = {};
      try {
        data = await response.json();
      } catch {
        data = {};
      }

      if (response.status === 404 || response.status === 410) {
        if (onSessionExpired) {
          await onSessionExpired();
        }
        setMessages((prev) => [
          ...prev,
          {
            role: 'ai',
            content: 'انتهت صلاحية الجلسة. تم فتح جلسة جديدة، يرجى إعادة تحميل ملف الـ PDF.',
            sources: [],
          },
        ]);
        return;
      }

      if (!response.ok) {
        throw new Error(data?.detail || data?.error || 'Chat request failed');
      }

      setMessages((prev) => [
        ...prev,
        {
          role: 'ai',
          content: data?.answer || 'ما لقيتش جواب حالياً.',
          sources: Array.isArray(data?.sources) ? data.sources : [],
        },
      ]);
    } catch (error) {
      console.error('Chat failed', error);
      setMessages((prev) => [
        ...prev,
        {
          role: 'ai',
          content: error?.message && /[\u0600-\u06FF]/.test(error.message)
            ? error.message
            : 'صار مشكل في الاتصال بالسيرفر. جرّب مرة أخرى.',
          sources: [],
        },
      ]);
    } finally {
      setIsThinking(false);
    }
  };

  return (
    <div className="chat-wrapper">
      <div className="chat-history">
        {messages.map((msg, i) => (
          <div key={i} className={`message ${msg.role}-msg`}>
            <div className="msg-text">{msg.content}</div>
            {msg.role === 'ai' && Array.isArray(msg.sources) && msg.sources.length > 0 && (
              <div className="sources-row">
                {msg.sources.map((src, idx) => {
                  const hasReliablePage =
                    typeof src.page === 'number' && src.page > 0;
                  const hasReliableScore =
                    typeof src.score === 'number' &&
                    src.score >= 0 &&
                    src.score <= 1;

                  return (
                    <div key={idx} className="source-card">
                      <div className="source-header">
                        <span className="source-doc">
                          {src.document || 'PDF'}
                        </span>
                        <div className="source-badges">
                          {hasReliablePage && (
                            <span className="page-tag">ص {src.page}</span>
                          )}
                          {hasReliableScore && (
                            <span className="source-score">
                              {Math.round(src.score * 100)}%
                            </span>
                          )}
                        </div>
                      </div>
                      <p className="source-excerpt">
                        {formatExcerpt(src.text)}
                      </p>
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        ))}
        {isThinking && (
          <div className="message ai-msg thinking-msg">
            <div className="msg-text">جارالبحث..</div>
          </div>
        )}
      </div>

      <div className="medical-disclaimer" role="note">
        لأغراض التثقيف والتوعية فقط، ولا تُغني هذه المعلومات عن استشارة الطبيب المختص.</div>

      <div className="input-area">
        <input
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder={
            hasDocument
              ? 'اسأل أي سؤال طبي بالدارجة...'
              : 'قم بتحميل ملف PDF أولاً للبدء...'
          }
          onKeyDown={(e) => e.key === 'Enter' && handleSendMessage()}
          disabled={!canAsk}
        />
        <button
          className="send-btn"
          onClick={handleSendMessage}
          disabled={!canAsk}
        >
          {isThinking ? (
            <span className="btn-dots">
              <span className="btn-dot"></span>
              <span className="btn-dot"></span>
              <span className="btn-dot"></span>
            </span>
          ) : (
            '←'
          )}
        </button>
      </div>
    </div>
  );
};

export default ChatInterface;

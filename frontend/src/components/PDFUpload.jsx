/* eslint-disable react/prop-types */
import { useState } from 'react';

const API_URL = import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000';

const PDFUpload = ({
  sessionId,
  ensureSession,
  onUploadSuccess,
  onSessionExpired,
  setIsIndexing,
}) => {
  const [uploadError, setUploadError] = useState('');
  const [isUploading, setIsUploading] = useState(false);
  const [isDragging, setIsDragging] = useState(false);

  const mapUploadError = (status, detail) => {
    if (status === 413) {
      return 'حجم ملف الـ PDF كبير برشا. جرّب ملف أصغر.';
    }
    if (status === 404 || status === 410) {
      return 'انتهت صلاحية الجلسة. تم فتح جلسة جديدة، أعد تحميل الملف.';
    }
    if (status === 400) {
      if (detail && detail.toLowerCase().includes('encrypted')) {
        return 'الملف محمي بكلمة سر. يرجى تحميل ملف PDF غير مشفر.';
      }
      if (detail && detail.toLowerCase().includes('empty')) {
        return 'الملف فارغ. يرجى اختيار ملف PDF صالح.';
      }
      return 'ملف الـ PDF غير صالح أو تعذر قراءة النص منه.';
    }
    return 'فشل تحميل الملف. تأكد من الاتصال بالخادم وحاول مرة أخرى.';
  };

  const uploadFile = async (file) => {
    if (!file || isUploading) return;

    setUploadError('');

    if (!file.name.toLowerCase().endsWith('.pdf')) {
      setUploadError('يرجى اختيار ملف بصيغة PDF فقط.');
      return;
    }

    setIsUploading(true);
    setIsIndexing(true);

    try {
      let activeSessionId = sessionId;
      if (!activeSessionId && ensureSession) {
        activeSessionId = await ensureSession();
      }
      if (!activeSessionId) {
        throw new Error('تعذر إنشاء جلسة مع الخادم.');
      }

      const formData = new FormData();
      formData.append('file', file);

      const response = await fetch(`${API_URL}/upload`, {
        method: 'POST',
        headers: { 'X-Session-Id': activeSessionId },
        body: formData,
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
        setUploadError(mapUploadError(response.status, data?.detail));
        return;
      }

      if (!response.ok) {
        setUploadError(mapUploadError(response.status, data?.detail));
        return;
      }

      onUploadSuccess(data.document_name || file.name);
    } catch (error) {
      console.error('Upload failed', error);
      setUploadError('صار مشكل في الاتصال بالسيرفر أثناء تحميل الملف.');
    } finally {
      setIsUploading(false);
      setIsIndexing(false);
    }
  };

  const handleFileChange = async (e) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (file) {
      await uploadFile(file);
    }
  };

  const handleDragEnter = (e) => {
    e.preventDefault();
    e.stopPropagation();
    if (!isUploading) {
      setIsDragging(true);
    }
  };

  const handleDragOver = (e) => {
    e.preventDefault();
    e.stopPropagation();
  };

  const handleDragLeave = (e) => {
    e.preventDefault();
    e.stopPropagation();
    if (!e.currentTarget.contains(e.relatedTarget)) {
      setIsDragging(false);
    }
  };

  const handleDrop = async (e) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(false);
    if (isUploading) return;
    const file = e.dataTransfer?.files?.[0];
    if (file) {
      await uploadFile(file);
    }
  };

  return (
    <div className="upload-wrapper">
      <div
        className={`upload-zone ${isDragging ? 'drag-over' : ''} ${isUploading ? 'uploading' : ''}`}
        onDragEnter={handleDragEnter}
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onDrop={handleDrop}
      >
        <input
          type="file"
          id="pdf-input"
          hidden
          onChange={handleFileChange}
          accept=".pdf"
          disabled={isUploading}
        />
        <label htmlFor="pdf-input" className="upload-label">
          <div className="upload-icon">PDF</div>
          <p>
            {isUploading
              ? 'جاري معالجة الملف...'
              : isDragging
                ? 'أفلت الملف هنا للتحميل'
                : 'اسحب ملف الـ PDF هنا أو اضغط للاختيار'}
          </p>
          <span className="upload-subtext">Cardiology Guides Only</span>
        </label>
      </div>
      {isUploading && (
        <div className="upload-progress" role="progressbar" aria-valuetext="جاري تحميل ومعالجة الملف">
          <div className="upload-progress-track">
            <div className="upload-progress-bar"></div>
          </div>
          <span className="upload-progress-text">جاري قراءة وفهرسة الملف...</span>
        </div>
      )}
      {uploadError && <p className="upload-error">{uploadError}</p>}
    </div>
  );
};

export default PDFUpload;

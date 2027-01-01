// Component giao diện chính của Chatbot PTIT RAG (CLO2).
// Trách nhiệm:
// - Hiển thị khung chat hỏi-đáp tiếng Việt và lưu lịch sử hội thoại trong phiên.
// - Hiển thị phần trích dẫn nguồn (tên file, số trang, đoạn văn gốc) dưới mỗi câu trả lời.
// - Kết nối FastAPI Backend qua biến môi trường VITE_BACKEND_URL (/chat, /upload, /documents).

import { useState } from "react";

const BACKEND_URL = import.meta.env.VITE_BACKEND_URL || "http://localhost:8000";

interface Citation {
  source: string;
  page: number | string;
  snippet: string;
}

interface Message {
  role: "user" | "assistant";
  content: string;
  citations?: Citation[];
}

export default function App() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [question, setQuestion] = useState("");
  const [loading, setLoading] = useState(false);

  const handleSend = async () => {
    const trimmed = question.trim();
    if (!trimmed || loading) return;

    setMessages((prev) => [...prev, { role: "user", content: trimmed }]);
    setQuestion("");
    setLoading(true);

    try {
      const res = await fetch(`${BACKEND_URL}/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: trimmed, top_k: 5 }),
      });
      const data = await res.json();
      setMessages((prev) => [
        ...prev,
        { role: "assistant", content: data.answer ?? "", citations: data.citations ?? [] },
      ]);
    } catch {
      setMessages((prev) => [
        ...prev,
        { role: "assistant", content: "Không thể kết nối tới Backend FastAPI." },
      ]);
    } finally {
      setLoading(false);
    }
  };

  return (
    <main style={{ maxWidth: 800, margin: "0 auto", padding: 24, fontFamily: "sans-serif" }}>
      <h1>PTIT RAG Document QA Assistant</h1>
      <p>Đặt câu hỏi về quy chế, thủ tục và sổ tay sinh viên PTIT.</p>

      <div style={{ border: "1px solid #ddd", borderRadius: 8, padding: 16, minHeight: 300 }}>
        {messages.map((msg, idx) => (
          <div key={idx} style={{ marginBottom: 12 }}>
            <strong>{msg.role === "user" ? "Sinh viên" : "Trợ lý AI"}:</strong> {msg.content}
            {msg.citations && msg.citations.length > 0 && (
              <details style={{ marginTop: 4 }}>
                <summary>Xem nguồn trích dẫn ({msg.citations.length})</summary>
                <ul>
                  {msg.citations.map((c, cIdx) => (
                    <li key={cIdx}>
                      [{c.source} - Trang {c.page}]: {c.snippet}
                    </li>
                  ))}
                </ul>
              </details>
            )}
          </div>
        ))}
      </div>

      <div style={{ display: "flex", gap: 8, marginTop: 12 }}>
        <input
          type="text"
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && handleSend()}
          placeholder="Nhập câu hỏi của bạn..."
          style={{ flex: 1, padding: 8 }}
        />
        <button onClick={handleSend} disabled={loading} style={{ padding: "8px 16px" }}>
          {loading ? "Đang xử lý..." : "Gửi"}
        </button>
      </div>
    </main>
  );
}

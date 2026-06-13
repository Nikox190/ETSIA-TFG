// Interfaz React del chat ETSIA: perfil academico, estado del backend,
// conversacion y envio de preguntas al endpoint FastAPI.
import React, { useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { AlertCircle, Bot, CheckCircle2, RefreshCw, Send, UserRound } from "lucide-react";
import brandLogo from "./assets/ChatGPT Image 5 may 2026, 10_57_40.png";
import "./styles.css";

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || "";

function App() {
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const [conversationId, setConversationId] = useState(() => sessionStorage.getItem("etsia_conversation_id") || null);
  const [degree, setDegree] = useState(() => localStorage.getItem("etsia_degree") || "");
  const [degreeYear, setDegreeYear] = useState(() => localStorage.getItem("etsia_degree_year") || "");
  const [academicCourse, setAcademicCourse] = useState(() => localStorage.getItem("etsia_academic_course") || "");
  const [profileOptions, setProfileOptions] = useState({ degrees: [], years: ["1", "2", "3", "4", "5"], academic_courses: [], default_academic_course: "" });
  const [ready, setReady] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const endRef = useRef(null);

  useEffect(() => {
    localStorage.removeItem("etsia_conversation_id");
    checkReady();
    loadProfileOptions();
  }, []);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

  useEffect(() => {
    if (conversationId) sessionStorage.setItem("etsia_conversation_id", conversationId);
  }, [conversationId]);

  useEffect(() => {
    degree ? localStorage.setItem("etsia_degree", degree) : localStorage.removeItem("etsia_degree");
  }, [degree]);

  useEffect(() => {
    degreeYear ? localStorage.setItem("etsia_degree_year", degreeYear) : localStorage.removeItem("etsia_degree_year");
  }, [degreeYear]);

  useEffect(() => {
    academicCourse ? localStorage.setItem("etsia_academic_course", academicCourse) : localStorage.removeItem("etsia_academic_course");
  }, [academicCourse]);

  async function checkReady() {
    try {
      const response = await fetch(`${API_BASE_URL}/api/ready`);
      if (!response.ok) throw new Error("No se pudo comprobar el backend.");
      setReady(await response.json());
    } catch (err) {
      setReady({ ready: false, checks: {} });
      setError(err.message || "Backend no disponible.");
    }
  }

  async function loadProfileOptions() {
    try {
      const response = await fetch(`${API_BASE_URL}/api/profile-options`);
      const payload = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(payload.detail || "No se pudieron cargar los grados.");
      setProfileOptions(payload);
      const storedAcademicCourse = localStorage.getItem("etsia_academic_course") || "";
      const availableCourses = payload.academic_courses || [];
      if (!storedAcademicCourse && payload.default_academic_course) {
        setAcademicCourse(payload.default_academic_course);
      } else if (storedAcademicCourse && !availableCourses.includes(storedAcademicCourse)) {
        setAcademicCourse(payload.default_academic_course || "");
      }
    } catch (err) {
      setError(err.message || "No se pudieron cargar los grados.");
    }
  }

  async function sendMessage(event) {
    event.preventDefault();
    const text = input.trim();
    if (!text || loading) return;
    setError("");
    setInput("");
    setMessages((current) => [...current, { role: "user", content: text }]);
    setLoading(true);
    try {
      const response = await fetch(`${API_BASE_URL}/api/chat`, {
        // El perfil seleccionado viaja con cada turno para reforzar filtros RAG.
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          message: text,
          conversation_id: conversationId,
          degree: degree || null,
          degree_year: degreeYear || null,
          academic_course: academicCourse || null,
        }),
      });
      const payload = await response.json().catch(() => ({}));
      if (!response.ok) {
        throw new Error(payload.detail || "No se pudo generar la respuesta.");
      }
      setConversationId(payload.conversation_id);
      setMessages((current) => [
        ...current,
        {
          role: "assistant",
          content: payload.answer,
          usedFallback: payload.used_fallback,
          failureReason: payload.failure_reason,
          plannerStatus: payload.planner_status,
          plannerWarning: payload.planner_warning,
          retrievalStatus: payload.retrieval_status,
          answerStatus: payload.answer_status,
          plan: payload.plan,
          coverage: payload.coverage,
          sources: payload.sources || [],
          warnings: payload.warnings || [],
        },
      ]);
    } catch (err) {
      setError(err.message || "No se pudo contactar con el backend.");
    } finally {
      setLoading(false);
    }
  }

  function resetConversation() {
    setConversationId(null);
    setMessages([]);
    sessionStorage.removeItem("etsia_conversation_id");
  }

  const selectedDegree = profileOptions.degrees.find((item) => item.name === degree);
  const yearOptions = selectedDegree?.years?.length ? selectedDegree.years : profileOptions.years;

  return (
    <main className="app-shell">
      <aside className="profile-panel">
        <div className="brand">
          <div className="brand-mark">
            <img className="brand-logo" src={brandLogo} alt="Logo ETSIA Chat" />
          </div>
          <div>
            <h1>ETSIA Chat</h1>
            <p>Asistente academico</p>
          </div>
        </div>

        <section className="profile-controls" aria-label="Perfil academico">
          <label>
            Grado
            <select value={degree} onChange={(event) => setDegree(event.target.value)}>
              <option value="">Sin seleccionar</option>
              {profileOptions.degrees.map((item) => (
                <option key={item.name} value={item.name}>{item.name}</option>
              ))}
            </select>
          </label>
          <label>
            Curso
            <select value={degreeYear} onChange={(event) => setDegreeYear(event.target.value)}>
              <option value="">Sin seleccionar</option>
              {yearOptions.map((year) => (
                <option key={year} value={year}>{year}</option>
              ))}
            </select>
          </label>
          <label>
            Curso académico
            <select value={academicCourse} onChange={(event) => setAcademicCourse(event.target.value)}>
              <option value="">Sin seleccionar</option>
              {(profileOptions.academic_courses || []).map((course) => (
                <option key={course} value={course}>{course}</option>
              ))}
            </select>
          </label>
        </section>

        <div className={`status ${ready?.ready ? "ready" : "not-ready"}`}>
          {ready?.ready ? <CheckCircle2 size={18} /> : <AlertCircle size={18} />}
          <span>{ready === null ? "Comprobando backend" : ready.ready ? "Backend listo" : "Backend no listo"}</span>
        </div>

        <button className="ghost-button" type="button" onClick={resetConversation}>
          <RefreshCw size={17} />
          Nueva conversacion
        </button>
      </aside>

      <section className="chat-panel">
        <div className="messages" aria-live="polite">
          {messages.length === 0 && (
            <div className="empty-state">
              <Bot size={28} />
              <h2>Pregunta sobre horarios, examenes, plazos de interés, guias docentes, profesores...</h2>
            </div>
          )}
          {messages.map((message, index) => (
            <article className={`message ${message.role}`} key={`${message.role}-${index}`}>
              <div className="avatar">{message.role === "user" ? <UserRound size={18} /> : <Bot size={18} />}</div>
              <div className="bubble">
                <p>{message.content}</p>
                {message.sources?.length > 0 && <span className="source-pill">{message.sources.length} fuentes</span>}
              </div>
            </article>
          ))}
          {loading && (
            <article className="message assistant">
              <div className="avatar"><Bot size={18} /></div>
              <div className="bubble typing">Pensando...</div>
            </article>
          )}
          <div ref={endRef} />
        </div>

        {error && <div className="error-banner">{error}</div>}

        <form className="composer" onSubmit={sendMessage}>
          <textarea
            value={input}
            onChange={(event) => setInput(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === "Enter" && !event.shiftKey) {
                event.preventDefault();
                sendMessage(event);
              }
            }}
            placeholder="Escribe tu pregunta..."
            rows={2}
          />
          <button type="submit" disabled={loading || !input.trim()} aria-label="Enviar">
            <Send size={20} />
          </button>
        </form>
      </section>
    </main>
  );
}

createRoot(document.getElementById("root")).render(<App />);

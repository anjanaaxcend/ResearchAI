"use client";

import { useState, useRef, useCallback, useEffect, Fragment } from "react";
import {
  uploadDocuments,
  researchStream,
  clearDocuments,
  deleteDocument,
  fetchSessions,
  fetchHealth,
  suggestQuestions,
  listDocuments,
  fetchDocumentKeywords,
  loginUser,
  registerUser,
  logoutUser,
  type Document,
  type ResearchResult,
  type Session,
  type Citation,
} from "@/lib/api";

// ── Sample questions ───────────────────────────────────────────────────
const SAMPLE_QUESTIONS = [
  "What is the attention mechanism in transformers?",
  "What are the main causes of climate change?",
  "Explain supervised vs unsupervised learning",
  "What is RAG and why does it reduce hallucination?",
  "How do carbon pricing mechanisms work?",
];

// ── Phase steps ────────────────────────────────────────────────────────
type Phase = "idle" | "embedding" | "searching" | "generating" | "done";
const PHASES: { key: Phase; label: string }[] = [
  { key: "embedding",  label: "Embedding Query" },
  { key: "searching",  label: "Searching Docs"  },
  { key: "generating", label: "Generating"       },
];

// ── SVG Icons ──────────────────────────────────────────────────────────
const IconFile = () => (
  <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
    <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>
    <polyline points="14 2 14 8 20 8"/>
  </svg>
);
const IconUpload = () => (
  <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round">
    <polyline points="16 16 12 12 8 16"/>
    <line x1="12" y1="12" x2="12" y2="21"/>
    <path d="M20.39 18.39A5 5 0 0 0 18 9h-1.26A8 8 0 1 0 3 16.3"/>
  </svg>
);
const IconTrash = () => (
  <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
    <polyline points="3 6 5 6 21 6"/>
    <path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"/>
    <path d="M10 11v6M14 11v6"/>
  </svg>
);
const IconSearch = () => (
  <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
    <circle cx="11" cy="11" r="8"/>
    <line x1="21" y1="21" x2="16.65" y2="16.65"/>
  </svg>
);
const IconCopy = () => (
  <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
    <rect x="9" y="9" width="13" height="13" rx="2" ry="2"/>
    <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/>
  </svg>
);
const IconDownload = () => (
  <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
    <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>
    <polyline points="7 10 12 15 17 10"/>
    <line x1="12" y1="15" x2="12" y2="3"/>
  </svg>
);
const IconCheck = () => (
  <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round">
    <polyline points="20 6 9 17 4 12"/>
  </svg>
);
const IconLogo = () => (
  <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
    <circle cx="11" cy="11" r="8"/>
    <path d="M11 8v3l2 2"/>
    <line x1="21" y1="21" x2="16.65" y2="16.65"/>
  </svg>
);
const IconArrowRight = () => (
  <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
    <line x1="5" y1="12" x2="19" y2="12"/>
    <polyline points="12 5 19 12 12 19"/>
  </svg>
);


// ── Phase Progress ─────────────────────────────────────────────────────
function PhaseProgress({ phase }: { phase: Phase }) {
  if (phase === "idle" || phase === "done") return null;
  return (
    <div className="phase-progress">
      {PHASES.map((p, i) => {
        const phaseOrder = { embedding: 0, searching: 1, generating: 2 };
        const currentOrder = phaseOrder[phase as keyof typeof phaseOrder] ?? -1;
        const thisOrder = phaseOrder[p.key as keyof typeof phaseOrder];
        const st = thisOrder < currentOrder ? "done" : thisOrder === currentOrder ? "active" : "";
        return (
          <span key={p.key} style={{ display: "flex", alignItems: "center" }}>
            <span className={`phase-step ${st}`}>
              <span className="phase-dot" />
              {st === "done" ? "✓ " : ""}{p.label}
            </span>
            {i < PHASES.length - 1 && <span className="phase-arrow">›</span>}
          </span>
        );
      })}
    </div>
  );
}

// ── Confidence Gauge ───────────────────────────────────────────────────
function ConfGauge({ confidence }: { confidence: number }) {
  const level = confidence >= 0.8 ? "high" : confidence >= 0.5 ? "medium" : "low";
  const label = level.toUpperCase();
  const pct   = Math.round(confidence * 100);
  return (
    <div className="conf-gauge-wrap">
      <span style={{ fontSize: 11, color: "var(--text-muted)", minWidth: 90 }}>Confidence</span>
      <div className="conf-gauge-track">
        <div
          className={`conf-gauge-fill ${level}`}
          style={{ "--conf-width": `${pct}%` } as React.CSSProperties}
        />
      </div>
      <span className={`conf-gauge-label ${level}`}>{label} {pct}%</span>
    </div>
  );
}

// ── Inline answer renderer ─────────────────────────────────────────────
function AnswerText({
  text,
  activeCitation,
  onCitationClick,
}: {
  text: string;
  activeCitation: number | null;
  onCitationClick: (id: number) => void;
}) {
  const parts = text.split(/(\[Source\s*\d+\])/g);
  return (
    <div className="answer-text">
      {parts.map((part, i) => {
        const match = part.match(/\[Source\s*(\d+)\]/);
        if (match) {
          const num = parseInt(match[1]);
          return (
            <button
              key={i}
              className={`citation-tag ${activeCitation === num ? "active" : ""}`}
              onClick={() => onCitationClick(num)}
              title={`Jump to Source ${num}`}
            >
              {match[0]}
            </button>
          );
        }
        return part.split("\n\n").map((para, j) =>
          para.trim() ? <p key={`${i}-${j}`}>{para.trim()}</p> : null
        );
      })}
    </div>
  );
}

// ── Loading Skeleton ───────────────────────────────────────────────────
function AnswerSkeleton({ phase }: { phase: Phase }) {
  return (
    <div className="answer-card">
      <PhaseProgress phase={phase} />
      <div className="answer-header">
        <div style={{ display: "flex", gap: 10, alignItems: "center" }}>
          <div className="skeleton skeleton-line" style={{ width: 90, height: 14 }} />
          <div className="skeleton" style={{ width: 60, height: 22, borderRadius: 6 }} />
        </div>
      </div>
      <div className="answer-body">
        {[100, 85, 92, 70, 95, 60].map((w, i) => (
          <div key={i} className="skeleton skeleton-line" style={{ width: `${w}%`, marginBottom: 12 }} />
        ))}
      </div>
    </div>
  );
}

// ── Suggested Questions Widget ─────────────────────────────────────────
function SuggestedQuestions({
  question,
  answer,
  onSelect,
}: {
  question: string;
  answer: string;
  onSelect: (q: string) => void;
}) {
  const [questions, setQuestions] = useState<string[]>([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    setLoading(true);
    setQuestions([]);
    suggestQuestions(question, answer).then((qs) => {
      setQuestions(qs);
      setLoading(false);
    });
  }, [question, answer]);

  if (!questions.length && !loading) return null;

  return (
    <div className="suggested-wrap">
      <div className="suggested-title">
        Follow-up Questions
        {loading && (
          <span style={{ marginLeft: 8, fontSize: 11, color: "var(--text-muted)", fontWeight: 400, display: "inline-flex", alignItems: "center", gap: 5 }}>
            <span className="spinner" style={{ width: 10, height: 10, border: "1.5px solid rgba(0,212,255,0.2)", borderTopColor: "var(--accent-cyan)", borderRadius: "50%", display: "inline-block" }} />
            loading...
          </span>
        )}
      </div>
      {questions.length > 0 && (
        <div className="suggested-list">
          {questions.map((q, i) => (
            <button key={i} className="suggested-q" onClick={() => onSelect(q)}>
              <span className="suggested-q-icon"><IconArrowRight /></span>
              {q}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}

// ── Main Page ──────────────────────────────────────────────────────────
export default function ResearchPage() {
  const [token, setToken]               = useState<string | null>(null);
  const [currentUsername, setCurrentUsername] = useState<string>("");
  const [authMode, setAuthMode]         = useState<"login" | "register">("login");
  const [authUsername, setAuthUsername] = useState("");
  const [authPassword, setAuthPassword] = useState("");
  const [authLoading, setAuthLoading]   = useState(false);
  const [authError, setAuthError]       = useState<string | null>(null);

  const [question, setQuestion]         = useState("");
  const [documents, setDocuments]       = useState<Document[]>([]);
  const [result, setResult]             = useState<ResearchResult | null>(null);
  const [streamingAnswer, setStreamingAnswer] = useState<string | null>(null);
  const [sessions, setSessions]         = useState<Session[]>([]);
  const [loading, setLoading]           = useState(false);
  const [uploading, setUploading]       = useState(false);
  const [error, setError]               = useState<string | null>(null);
  const [activeCitation, setActiveCitation] = useState<number | null>(null);
  const [dragOver, setDragOver]         = useState(false);
  const [health, setHealth]             = useState<{ status: string; total_chunks: number } | null>(null);
  const [phase, setPhase]               = useState<Phase>("idle");
  const [tokenCount, setTokenCount]     = useState(0);
  const [tokenRate, setTokenRate]       = useState(0);
  const [copied, setCopied]             = useState(false);
  const [docKeywords, setDocKeywords]   = useState<Record<string, { word: string; count: number }[]>>({});

  const fileInputRef  = useRef<HTMLInputElement>(null);
  const textareaRef   = useRef<HTMLTextAreaElement>(null);
  const streamStartTs = useRef<number>(0);
  const tokenCountRef = useRef(0);
  const rafFlushRef   = useRef<number | null>(null);
  const pendingTokens = useRef("");

  // Initialize token from localStorage on mount
  useEffect(() => {
    const t = localStorage.getItem("research_ai_token");
    const u = localStorage.getItem("research_ai_username");
    if (t && u) {
      setToken(t);
      setCurrentUsername(u);
    }
  }, []);

  // Load user-scoped data when token changes
  useEffect(() => {
    if (!token) return;

    const loadDocs = () =>
      listDocuments()
        .then((res) => setDocuments(res.documents))
        .catch(() => {});

    const loadKeywords = () =>
      fetchDocumentKeywords()
        .then((r) => setDocKeywords(r.keywords))
        .catch(() => {});

    fetchHealth()
      .then((h) => {
        setHealth(h);
        if (h.status === "ok") {
          loadDocs();
          setTimeout(() => { loadDocs(); loadKeywords(); }, 1500);
        }
      })
      .catch(() => setHealth({ status: "offline", total_chunks: 0 }));

    fetchSessions(15)
      .then((r) => setSessions(r.sessions))
      .catch(() => {});
  }, [token]);

  const handleLogout = useCallback(() => {
    logoutUser();
    setToken(null);
    setCurrentUsername("");
    setDocuments([]);
    setSessions([]);
    setResult(null);
    setStreamingAnswer(null);
    setPhase("idle");
  }, []);

  const handleAuthSubmit = useCallback(async (e: React.FormEvent) => {
    e.preventDefault();
    if (!authUsername.trim() || !authPassword.trim()) {
      setAuthError("Username and password are required.");
      return;
    }
    setAuthError(null);
    setAuthLoading(true);
    try {
      if (authMode === "login") {
        const res = await loginUser(authUsername, authPassword);
        setToken(res.access_token);
        setCurrentUsername(res.username);
        setAuthUsername("");
        setAuthPassword("");
      } else {
        await registerUser(authUsername, authPassword);
        // Automatically log in after registration
        const res = await loginUser(authUsername, authPassword);
        setToken(res.access_token);
        setCurrentUsername(res.username);
        setAuthUsername("");
        setAuthPassword("");
      }
    } catch (err: any) {
      setAuthError(err.message || "Authentication failed.");
    } finally {
      setAuthLoading(false);
    }
  }, [authMode, authUsername, authPassword]);

  // Upload
  const handleUpload = useCallback(async (files: FileList | null) => {
    if (!files || files.length === 0) return;
    const validFiles = Array.from(files).filter((f) => /\.(pdf|docx?|txt)$/i.test(f.name));
    if (validFiles.length === 0) { setError("Only PDF, DOCX, and TXT files are supported."); return; }
    setError(null); setUploading(true);
    try {
      const res = await uploadDocuments(validFiles);
      setDocuments(res.documents);
      setHealth((h) => h ? { ...h, total_chunks: res.total_chunks } : null);
      // Refresh keywords after upload
      fetchDocumentKeywords().then((r) => setDocKeywords(r.keywords)).catch(() => {});
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : "Upload failed");
    } finally { setUploading(false); }
  }, []);

  // Drag
  const onDragOver  = useCallback((e: React.DragEvent) => { e.preventDefault(); setDragOver(true); }, []);
  const onDragLeave = useCallback(() => setDragOver(false), []);
  const onDrop      = useCallback((e: React.DragEvent) => { e.preventDefault(); setDragOver(false); handleUpload(e.dataTransfer.files); }, [handleUpload]);

  // Research
  const handleResearch = useCallback(async (overrideQ?: string) => {
    const q = (overrideQ ?? question).trim();
    if (!q || loading) return;
    if (documents.length === 0) { setError("Please upload at least one document first."); return; }
    setError(null); setLoading(true); setResult(null);
    setStreamingAnswer(""); setActiveCitation(null);
    setTokenCount(0); setTokenRate(0);
    tokenCountRef.current = 0;
    setPhase("searching");
    streamStartTs.current = Date.now();

    try {
      const res = await researchStream(q, (delta) => {
        setPhase((p) => p !== "generating" ? "generating" : p);
        tokenCountRef.current += delta.length;
        pendingTokens.current += delta;
        if (!rafFlushRef.current) {
          rafFlushRef.current = requestAnimationFrame(() => {
            const elapsed = (Date.now() - streamStartTs.current) / 1000;
            const rate = elapsed > 0 ? Math.round(tokenCountRef.current / elapsed) : 0;
            setStreamingAnswer((prev) => (prev ?? "") + pendingTokens.current);
            setTokenCount(tokenCountRef.current);
            setTokenRate(rate);
            pendingTokens.current = "";
            rafFlushRef.current = null;
          });
        }
      });
      if (rafFlushRef.current) { cancelAnimationFrame(rafFlushRef.current); rafFlushRef.current = null; }
      setPhase("done");
      setStreamingAnswer(null);
      setResult(res);
      if (overrideQ) setQuestion(overrideQ);
      fetchSessions(15).then((r) => setSessions(r.sessions)).catch(() => {});
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : "Research failed");
      setStreamingAnswer(null);
      setPhase("idle");
    } finally {
      setLoading(false);
    }
  }, [question, loading, documents]);

  // Keyboard
  const onKeyDown = useCallback((e: React.KeyboardEvent) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") { e.preventDefault(); handleResearch(); }
  }, [handleResearch]);

  // Citation click
  const handleCitationClick = useCallback((id: number) => {
    setActiveCitation((prev) => (prev === id ? null : id));
    setTimeout(() => {
      document.getElementById(`citation-${id}`)?.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }, 50);
  }, []);

  // Clear all
  const handleClear = useCallback(async () => {
    await clearDocuments().catch(() => {});
    setDocuments([]); setResult(null); setActiveCitation(null);
    setHealth((h) => h ? { ...h, total_chunks: 0 } : null);
  }, []);

  // Delete single document
  const handleDeleteDoc = useCallback(async (filename: string) => {
    try {
      const res = await deleteDocument(filename);
      setDocuments(res.documents);
      setHealth((h) => h ? { ...h, total_chunks: res.total_chunks } : null);
      if (result) setResult(null);
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : "Delete failed");
    }
  }, [result]);

  // Auto-resize textarea
  const onTextareaInput = useCallback(() => {
    const el = textareaRef.current;
    if (el) { el.style.height = "auto"; el.style.height = Math.min(el.scrollHeight, 180) + "px"; }
  }, []);

  // Copy answer
  const handleCopy = useCallback(() => {
    const textToCopy = result?.answer || streamingAnswer || "";
    if (!textToCopy) return;
    navigator.clipboard.writeText(textToCopy).then(() => {
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    });
  }, [result, streamingAnswer]);

  // Export as Markdown
  const handleExport = useCallback(() => {
    if (!result) return;
    const lines = [
      `# Research Answer\n`,
      `**Question:** ${question}\n`,
      `**Confidence:** ${Math.round(result.confidence * 100)}%\n`,
      `\n## Answer\n`,
      result.answer,
      `\n\n## Sources\n`,
      ...result.citations.map(c =>
        `### Source ${c.id} — ${c.document}\n> ${c.passage}\n\n*Relevance: ${Math.round(c.relevance_score * 100)}% | ${c.cited ? "Cited" : "Retrieved, not cited"}*\n`
      ),
    ];
    const blob = new Blob([lines.join("\n")], { type: "text/markdown" });
    const url  = URL.createObjectURL(blob);
    const a    = document.createElement("a");
    a.href = url; a.download = "research_answer.md"; a.click();
    URL.revokeObjectURL(url);
  }, [result, question]);

  const handleSelectSession = useCallback((s: Session) => {
    setQuestion(s.question);
    setResult({
      answer: s.answer,
      citations: s.citations,
      found_in_sources: s.found !== 0,
      confidence: s.confidence,
      sources_searched: s.citations.length,
      session_id: s.id,
    });
    setStreamingAnswer(null);
    setActiveCitation(null);
  }, []);

  const isOnline = health?.status === "ok";

  if (!token) {
    return (
      <div className="auth-shell" style={{ display: "flex", alignItems: "center", justifyContent: "center", minHeight: "100vh", position: "relative", overflow: "hidden", background: "radial-gradient(ellipse at bottom, #1b2735 0%, #090a0f 100%)", fontFamily: "var(--font-sans)" }}>
        {/* background effects */}
        <div className="bg-circles" aria-hidden="true" />
        
        <div className="auth-card" style={{ background: "rgba(255, 255, 255, 0.03)", border: "1px solid rgba(255, 255, 255, 0.08)", backdropFilter: "blur(16px)", borderRadius: "16px", padding: "40px", width: "400px", zIndex: 10, boxShadow: "0 8px 32px 0 rgba(0, 0, 0, 0.37)" }}>
          <div className="header-logo" style={{ marginBottom: "30px", justifyContent: "center", display: "flex", alignItems: "center", gap: 10 }}>
            <div className="logo-icon" aria-hidden="true" style={{ width: 36, height: 36, display: "flex", alignItems: "center", justifyContent: "center", color: "var(--accent-cyan)" }}><IconLogo /></div>
            <div>
              <div className="logo-text" style={{ fontSize: 24, fontWeight: 700, letterSpacing: "-0.5px", color: "var(--text-primary)" }}>ResearchAI</div>
              <div className="logo-sub" style={{ fontSize: 11, color: "var(--text-muted)" }}>Citation-Backed Research Assistant</div>
            </div>
          </div>

          <form onSubmit={handleAuthSubmit} style={{ display: "flex", flexDirection: "column", gap: "15px" }}>
            <h2 style={{ fontSize: "18px", fontWeight: 600, color: "var(--text-primary)", marginBottom: "5px", textAlign: "center" }}>
              {authMode === "login" ? "Sign In" : "Create Account"}
            </h2>

            {authError && (
              <div style={{ color: "#fca5a5", background: "rgba(239, 68, 68, 0.15)", border: "1px solid rgba(239, 68, 68, 0.3)", borderRadius: "8px", padding: "10px", fontSize: "13px" }}>
                {authError}
              </div>
            )}

            <div style={{ display: "flex", flexDirection: "column", gap: "6px" }}>
              <label htmlFor="auth-username" style={{ fontSize: "11px", color: "var(--text-muted)", textTransform: "uppercase", letterSpacing: "0.05em" }}>Username</label>
              <input
                id="auth-username"
                type="text"
                placeholder="Enter username"
                value={authUsername}
                onChange={(e) => setAuthUsername(e.target.value)}
                style={{ background: "rgba(255,255,255,0.04)", border: "1px solid rgba(255,255,255,0.1)", borderRadius: "8px", padding: "12px", color: "var(--text-primary)", fontSize: "14px", outline: "none", transition: "all 0.2s" }}
                onFocus={(e) => { e.target.style.borderColor = "var(--accent-cyan)"; e.target.style.background = "rgba(255,255,255,0.06)"; }}
                onBlur={(e) => { e.target.style.borderColor = "rgba(255,255,255,0.1)"; e.target.style.background = "rgba(255,255,255,0.04)"; }}
              />
            </div>

            <div style={{ display: "flex", flexDirection: "column", gap: "6px" }}>
              <label htmlFor="auth-password" style={{ fontSize: "11px", color: "var(--text-muted)", textTransform: "uppercase", letterSpacing: "0.05em" }}>Password</label>
              <input
                id="auth-password"
                type="password"
                placeholder="Enter password"
                value={authPassword}
                onChange={(e) => setAuthPassword(e.target.value)}
                style={{ background: "rgba(255,255,255,0.04)", border: "1px solid rgba(255,255,255,0.1)", borderRadius: "8px", padding: "12px", color: "var(--text-primary)", fontSize: "14px", outline: "none", transition: "all 0.2s" }}
                onFocus={(e) => { e.target.style.borderColor = "var(--accent-cyan)"; e.target.style.background = "rgba(255,255,255,0.06)"; }}
                onBlur={(e) => { e.target.style.borderColor = "rgba(255,255,255,0.1)"; e.target.style.background = "rgba(255,255,255,0.04)"; }}
              />
            </div>

            <button
               type="submit"
               disabled={authLoading}
               style={{ background: "linear-gradient(135deg, var(--accent-blue) 0%, var(--accent-cyan) 100%)", border: "none", borderRadius: "8px", padding: "14px", color: "#ffffff", fontWeight: 600, cursor: "pointer", transition: "all 0.3s ease", marginTop: "10px", display: "flex", alignItems: "center", justifyContent: "center", gap: 8 }}
            >
              {authLoading ? (
                 <div className="spinner" style={{ width: 14, height: 14, border: "2px solid rgba(255,255,255,0.2)", borderTopColor: "#fff", borderRadius: "50%" }} />
              ) : (
                authMode === "login" ? "Sign In" : "Sign Up"
              )}
            </button>

            <div style={{ textAlign: "center", marginTop: "15px", fontSize: "13px" }}>
              <span style={{ color: "var(--text-muted)" }}>
                {authMode === "login" ? "New to ResearchAI? " : "Already have an account? "}
              </span>
              <button
                type="button"
                onClick={() => { setAuthMode(authMode === "login" ? "register" : "login"); setAuthError(null); }}
                style={{ background: "none", border: "none", color: "var(--accent-cyan)", cursor: "pointer", fontWeight: 500, padding: 0 }}
              >
                {authMode === "login" ? "Create an account" : "Sign in here"}
              </button>
            </div>
          </form>
        </div>
      </div>
    );
  }

  // ════════════════════════════════════════════════════════════════
  return (
    <div className="app-shell">
      {/* decorative background rings */}
      <div className="bg-circles" aria-hidden="true" />

      {/* ── Header ────────────────────────────────────────── */}
      <header className="header">
        <div className="header-logo">
          <div className="logo-icon" aria-hidden="true"><IconLogo /></div>
          <div>
            <div className="logo-text">ResearchAI</div>
            <div className="logo-sub">Document Q&amp;A with Citations</div>
          </div>
        </div>
        <div className="header-stats" style={{ display: "flex", alignItems: "center", gap: 12 }}>
          {/* Authenticated user indicator */}
          <div style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 12, background: "rgba(255,255,255,0.04)", padding: "5px 10px", borderRadius: "6px", border: "1px solid rgba(255,255,255,0.06)", color: "var(--text-primary)" }}>
            <svg width="10" height="10" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" style={{ color: "var(--accent-cyan)" }}>
              <path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2" />
              <circle cx="12" cy="7" r="4" />
            </svg>
            <span>{currentUsername}</span>
          </div>

          <button
            onClick={handleLogout}
            title="Log Out"
            style={{
              background: "rgba(239, 68, 68, 0.08)",
              border: "1px solid rgba(239, 68, 68, 0.2)",
              borderRadius: "6px",
              color: "#fca5a5",
              fontSize: 11,
              fontFamily: "var(--font-sans)",
              padding: "5px 10px",
              cursor: "pointer",
              transition: "all 0.2s ease"
            }}
            onMouseEnter={e => {
              (e.currentTarget as HTMLButtonElement).style.background = "rgba(239, 68, 68, 0.2)";
              (e.currentTarget as HTMLButtonElement).style.borderColor = "rgba(239, 68, 68, 0.5)";
              (e.currentTarget as HTMLButtonElement).style.color = "#ef4444";
            }}
            onMouseLeave={e => {
              (e.currentTarget as HTMLButtonElement).style.background = "rgba(239, 68, 68, 0.08)";
              (e.currentTarget as HTMLButtonElement).style.borderColor = "rgba(239, 68, 68, 0.2)";
              (e.currentTarget as HTMLButtonElement).style.color = "#fca5a5";
            }}
          >
            Logout
          </button>

          <div className="stat-pill">
            <span className="dot" style={{ background: isOnline ? "var(--accent-green)" : "var(--accent-red)" }} />
            {isOnline ? "Connected" : "Offline"}
          </div>
          {documents.length > 0 && (
            <div className="stat-pill">
              {documents.length} doc{documents.length !== 1 ? "s" : ""} &bull; {health?.total_chunks ?? 0} chunks
            </div>
          )}
        </div>
      </header>

      {/* ── Main layout ───────────────────────────────────── */}
      <div className="main-layout">

        {/* ── Sidebar ───────────────────────────────────────── */}
        <aside className="sidebar">
          <div className="sidebar-scroll">

            {/* Upload */}
            <section>
              <div className="sidebar-section-title">Source Documents</div>
              <div
                className={`upload-zone ${dragOver ? "drag-over" : ""}`}
                onDragOver={onDragOver} onDragLeave={onDragLeave} onDrop={onDrop}
                onClick={() => fileInputRef.current?.click()}
                role="button" tabIndex={0} aria-label="Upload documents"
                onKeyDown={(e) => e.key === "Enter" && fileInputRef.current?.click()}
              >
                <input
                  ref={fileInputRef} type="file" multiple accept=".pdf,.doc,.docx,.txt"
                  onChange={(e) => handleUpload(e.target.files)}
                  aria-label="File input" onClick={(e) => e.stopPropagation()}
                  style={{ position: "absolute", inset: 0, opacity: 0, cursor: "pointer", width: "100%" }}
                />
                <span className="upload-icon"><IconUpload /></span>
                <div className="upload-title">Drop files or click to browse</div>
                <div className="upload-subtitle">Upload your research sources</div>
                <div className="upload-formats">
                  {["PDF", "DOCX", "TXT"].map((f) => (
                    <span key={f} className="format-tag">.{f.toLowerCase()}</span>
                  ))}
                </div>
              </div>

              {uploading && (
                <div className="uploading-indicator" style={{ marginTop: 10 }}>
                  <div className="spinner" style={{ width: 14, height: 14, border: "2px solid rgba(0,212,255,0.2)", borderTopColor: "var(--accent-cyan)", borderRadius: "50%" }} />
                  Processing documents...
                </div>
              )}

              {documents.length > 0 && (
                <div className="doc-list" style={{ marginTop: 12 }}>
                  {documents.map((doc) => (
                    <div key={doc.name} className="doc-card">
                      <span className="doc-icon"><IconFile /></span>
                      <div className="doc-info">
                        <div className="doc-name" title={doc.name}>{doc.name}</div>
                        <div className="doc-chunks">{doc.chunks} chunks</div>
                      </div>
                      <button
                        onClick={() => handleDeleteDoc(doc.name)}
                        title={`Remove ${doc.name}`}
                        style={{
                          background: "rgba(239,68,68,0.08)",
                          border: "1px solid rgba(239,68,68,0.2)",
                          borderRadius: "6px",
                          color: "#fca5a5",
                          fontSize: 13,
                          fontFamily: "var(--font-sans)",
                          width: 26,
                          height: 26,
                          display: "flex",
                          alignItems: "center",
                          justifyContent: "center",
                          cursor: "pointer",
                          flexShrink: 0,
                          transition: "all 0.2s ease",
                          lineHeight: 1,
                        }}
                        onMouseEnter={e => {
                          (e.currentTarget as HTMLButtonElement).style.background = "rgba(239,68,68,0.2)";
                          (e.currentTarget as HTMLButtonElement).style.borderColor = "rgba(239,68,68,0.5)";
                          (e.currentTarget as HTMLButtonElement).style.color = "#ef4444";
                        }}
                        onMouseLeave={e => {
                          (e.currentTarget as HTMLButtonElement).style.background = "rgba(239,68,68,0.08)";
                          (e.currentTarget as HTMLButtonElement).style.borderColor = "rgba(239,68,68,0.2)";
                          (e.currentTarget as HTMLButtonElement).style.color = "#fca5a5";
                        }}
                      >
                        <IconTrash />
                      </button>
                    </div>
                  ))}
                  <button
                    onClick={handleClear}
                    style={{ width: "100%", marginTop: 4, background: "rgba(239,68,68,0.08)", border: "1px solid rgba(239,68,68,0.2)", borderRadius: "var(--radius-md)", color: "#fca5a5", fontSize: 12, fontFamily: "var(--font-sans)", padding: "8px", cursor: "pointer", transition: "all var(--transition)" }}
                  >
                    Clear all documents
                  </button>
                </div>
              )}
            </section>


            {/* Session history */}
            {sessions.length > 0 && (
              <section>
                <div className="sidebar-section-title">Research History</div>
                <div className="history-list">
                  {sessions.slice(0, 8).map((s) => {
                    const level = s.confidence >= 0.8 ? "HIGH" : s.confidence >= 0.5 ? "MEDIUM" : "LOW";
                    return (
                      <div
                        key={s.id} className="history-item"
                        onClick={() => handleSelectSession(s)}
                        title="Click to view this research result"
                      >
                        <div className="history-q">{s.question}</div>
                        <div className="history-meta">
                          <span className={`conf-badge conf-${level}`}>{level}</span>
                          <span>{new Date(s.created_at).toLocaleTimeString()}</span>
                        </div>
                      </div>
                    );
                  })}
                </div>
              </section>
            )}
          </div>
        </aside>

        {/* ── Main content ───────────────────────────────────── */}
        <main className="main-content">
          <div className="content-scroll">

            {/* Hero */}
            <div className="hero" style={{ minHeight: 80 }}>
              <h1 className="hero-title">Ask anything about your documents</h1>
              <p className="hero-sub">
                Upload source documents, ask research questions, and get precise answers with inline citations.
              </p>
            </div>

            {/* Error */}
            {error && (
              <div className="error-banner" role="alert">
                {error}
                <button onClick={() => setError(null)} style={{ marginLeft: "auto", background: "none", border: "none", color: "inherit", cursor: "pointer", fontSize: 16 }}>×</button>
              </div>
            )}

            {/* Research input */}
            <div className="research-box">
              <textarea
                ref={textareaRef}
                id="research-input"
                className="research-textarea"
                placeholder="Ask a research question about your uploaded documents..."
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                onInput={onTextareaInput}
                onKeyDown={onKeyDown}
                rows={2}
                aria-label="Research question input"
              />
              <div className="research-actions">
                <div className="sample-questions">
                  {SAMPLE_QUESTIONS.slice(0, 3).map((q) => (
                    <button key={q} className="sample-q" onClick={() => { setQuestion(q); textareaRef.current?.focus(); }}>
                      {q}
                    </button>
                  ))}
                </div>
                <button
                  id="research-submit-btn"
                  className="research-btn"
                  onClick={() => handleResearch()}
                  disabled={loading || !question.trim()}
                  aria-label="Submit research question"
                >
                  {loading ? (
                    <><div className="spinner" /> Searching...</>
                  ) : (
                    <><IconSearch /> Search</>
                  )}
                </button>
              </div>
              <div style={{ marginTop: 8, fontSize: 11, color: "var(--text-muted)" }}>
                Tip: Press <kbd style={{ background: "var(--bg-elevated)", borderRadius: 4, padding: "1px 5px", fontFamily: "var(--font-mono)", fontSize: 10 }}>Ctrl+Enter</kbd> to submit
              </div>
            </div>

            {/* Phase + skeleton while waiting for first token */}
            {loading && streamingAnswer === "" && <AnswerSkeleton phase={phase} />}

            {/* Live streaming answer */}
            {(streamingAnswer !== null && streamingAnswer !== "") && (
              <div className="answer-card streaming">
                <PhaseProgress phase={phase} />
                <div className="answer-header">
                  <div className="answer-header-left">
                    <span className="answer-label">Answer</span>
                    <span className="stat-pill" style={{ fontSize: 11 }}>Generating...</span>
                  </div>
                  <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
                    <button
                      className={`action-btn ${copied ? "copied" : ""}`}
                      onClick={handleCopy}
                      style={{ padding: "4px 10px", fontSize: 11 }}
                    >
                      {copied ? <><IconCheck /> Copied</> : <><IconCopy /> Copy</>}
                    </button>
                    <div className="token-counter">
                      <span className="token-counter-dot" />
                      {tokenRate} tok/s &middot; {tokenCount} tokens
                    </div>
                  </div>
                </div>
                <div className="answer-body">
                  <div className="answer-text" style={{ whiteSpace: "pre-wrap" }}>
                    {streamingAnswer}
                    <span style={{ display: "inline-block", width: 2, height: "1em", background: "var(--accent-cyan)", marginLeft: 2, verticalAlign: "text-bottom" }} />
                  </div>
                </div>
              </div>
            )}

            {/* Empty states */}
            {!loading && !result && documents.length === 0 && (
              <div className="empty-state">
                <div className="empty-icon" style={{ color: "var(--text-muted)" }}><IconUpload /></div>
                <div className="empty-title">No documents loaded</div>
                <div className="empty-sub">
                  Upload PDF, DOCX, or TXT files in the sidebar to get started. Sample documents are in{" "}
                  <code style={{ fontFamily: "var(--font-mono)", fontSize: 11 }}>backend/sample_docs/</code>.
                </div>
              </div>
            )}
            {!loading && !result && documents.length > 0 && (
              <div className="empty-state">
                <div className="empty-icon" style={{ color: "var(--text-muted)" }}><IconSearch /></div>
                <div className="empty-title">Ready to search</div>
                <div className="empty-sub">
                  {documents.length} document{documents.length !== 1 ? "s" : ""} loaded with {health?.total_chunks ?? 0} searchable chunks. Ask a question above.
                </div>
              </div>
            )}

            {/* Final answer */}
            {!loading && result && (
              <>
                <div className="answer-card">
                  <div className="answer-header">
                    <div className="answer-header-left">
                      <span className="answer-label">Answer</span>
                      <span className="stat-pill" style={{ fontSize: 11 }}>
                        {result.sources_searched} sources searched
                      </span>
                    </div>
                    <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
                      <button
                        className={`action-btn ${copied ? "copied" : ""}`}
                        onClick={handleCopy}
                        style={{ padding: "4px 10px", fontSize: 11 }}
                      >
                        {copied ? <><IconCheck /> Copied</> : <><IconCopy /> Copy</>}
                      </button>
                    </div>
                  </div>

                  {/* Confidence gauge */}
                  <ConfGauge confidence={result.confidence} />

                  <div className="answer-body" style={{ marginTop: 12 }}>
                    {!result.found_in_sources && (
                      <div className="not-found-banner">
                        The sources may not fully cover this question — consider uploading more relevant documents.
                      </div>
                    )}
                    <AnswerText
                      text={result.answer}
                      activeCitation={activeCitation}
                      onCitationClick={handleCitationClick}
                    />
                  </div>

                  {/* Action buttons */}
                  <div className="answer-actions">
                    <button className={`action-btn ${copied ? "copied" : ""}`} onClick={handleCopy}>
                      {copied ? <><IconCheck /> Copied!</> : <><IconCopy /> Copy Answer</>}
                    </button>
                    <button className="action-btn" onClick={handleExport}>
                      <IconDownload /> Export .md
                    </button>
                  </div>
                </div>

                {/* Suggested follow-ups */}
                <SuggestedQuestions
                  question={question}
                  answer={result.answer}
                  onSelect={(q) => handleResearch(q)}
                />

                {/* Citations Table */}
                {result.citations.length > 0 && (
                  <div>
                    <div className="citations-title" style={{ marginTop: 24, fontSize: 13, fontWeight: 600, textTransform: "uppercase", letterSpacing: "0.08em", color: "var(--text-muted)" }}>
                      Source Citations
                    </div>
                    <div className="citations-table-container">
                      <table className="citations-table">
                        <thead>
                          <tr>
                            <th>#</th>
                            <th>Document</th>
                            <th>Relevance</th>
                            <th>Cited</th>
                          </tr>
                        </thead>
                        <tbody>
                          {result.citations.map((c) => {
                            const isHighlighted = activeCitation === c.id;
                            const pct = Math.round(c.relevance_score * 100);
                            return (
                              <Fragment key={c.id}>
                                <tr
                                  id={`citation-row-${c.id}`}
                                  className={`clickable-row ${isHighlighted ? "highlighted-row" : ""}`}
                                  onClick={() => handleCitationClick(c.id)}
                                >
                                  <td><strong>{c.id}</strong></td>
                                  <td><IconFile /> {c.document}</td>
                                  <td>
                                    <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                                      <div className="relevance-bar-bg" style={{ width: 60, height: 6, borderRadius: 3, overflow: "hidden", background: "rgba(255,255,255,0.06)" }}>
                                        <div className="relevance-bar-fill" style={{ width: `${pct}%`, height: "100%", background: "var(--accent-cyan)" }} />
                                      </div>
                                      <span>{pct}%</span>
                                    </div>
                                  </td>
                                  <td>
                                    {c.cited ? (
                                      <span className="badge-yes">Yes</span>
                                    ) : (
                                      <span className="badge-no">No</span>
                                    )}
                                  </td>
                                </tr>
                                {isHighlighted && (
                                  <tr className="passage-drawer-row">
                                    <td colSpan={4}>
                                      <div className="passage-drawer-content">
                                        <strong style={{ color: "var(--accent-cyan)" }}>Retrieved Excerpt:</strong>
                                        <p style={{ marginTop: 6, fontStyle: "italic" }}>&ldquo;{c.passage}&rdquo;</p>
                                      </div>
                                    </td>
                                  </tr>
                                )}
                              </Fragment>
                            );
                          })}
                        </tbody>
                      </table>
                    </div>
                  </div>
                )}

              </>
            )}

            <div style={{ height: 40 }} />
          </div>
        </main>
      </div>
    </div>
  );
}

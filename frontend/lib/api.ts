// lib/api.ts — typed API client for the FastAPI backend

const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

export interface Citation {
  id: number;
  document: string;
  passage: string;
  relevance_score: number;
  cited: boolean;
}

export interface ResearchResult {
  answer: string;
  citations: Citation[];
  found_in_sources: boolean;
  confidence: number;
  sources_searched: number;
  session_id: string;
}

export interface Document {
  name: string;
  chunks: number;
}

export interface UploadResult {
  uploaded: { filename: string; chunks: number; status: string }[];
  total_chunks: number;
  documents: Document[];
}

export interface Session {
  id: string;
  question: string;
  answer: string;
  citations: Citation[];
  confidence: number;
  found: number;
  created_at: string;
}

export interface HealthStatus {
  status: string;
  documents: number;
  total_chunks: number;
  model: string;
  embedding_model: string;
}

// ── API calls ──────────────────────────────────────────────────────────

function getAuthHeaders(headers: Record<string, string> = {}): Record<string, string> {
  if (typeof window !== "undefined") {
    const token = localStorage.getItem("research_ai_token");
    if (token) {
      return {
        ...headers,
        "Authorization": `Bearer ${token}`
      };
    }
  }
  return headers;
}

export async function loginUser(username: string, password: string): Promise<{ access_token: string; username: string }> {
  const res = await fetch(`${API_BASE}/api/auth/login`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ username, password }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || "Login failed");
  }
  const data = await res.json();
  if (typeof window !== "undefined") {
    localStorage.setItem("research_ai_token", data.access_token);
    localStorage.setItem("research_ai_username", data.username);
  }
  return data;
}

export async function registerUser(username: string, password: string): Promise<{ message: string }> {
  const res = await fetch(`${API_BASE}/api/auth/register`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ username, password }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || "Registration failed");
  }
  return res.json();
}

export function logoutUser(): void {
  if (typeof window !== "undefined") {
    localStorage.removeItem("research_ai_token");
    localStorage.removeItem("research_ai_username");
  }
}

export async function fetchHealth(): Promise<HealthStatus> {
  const res = await fetch(`${API_BASE}/api/health`);
  if (!res.ok) throw new Error("Backend unreachable");
  return res.json();
}

export async function uploadDocuments(files: File[]): Promise<UploadResult> {
  const form = new FormData();
  files.forEach((f) => form.append("files", f));
  const res = await fetch(`${API_BASE}/api/upload`, {
    method: "POST",
    headers: getAuthHeaders(),
    body: form,
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || "Upload failed");
  }
  return res.json();
}

export async function researchQuestion(
  question: string,
  topK = 5
): Promise<ResearchResult> {
  const res = await fetch(`${API_BASE}/api/research`, {
    method: "POST",
    headers: getAuthHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify({ question, top_k: topK }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || "Research failed");
  }
  return res.json();
}

/**
 * Streaming research — calls onToken for each delta, resolves with the full result.
 */
export async function researchStream(
  question: string,
  onToken: (delta: string) => void,
  topK = 5
): Promise<ResearchResult> {
  const res = await fetch(`${API_BASE}/api/research/stream`, {
    method: "POST",
    headers: getAuthHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify({ question, top_k: topK }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || "Research failed");
  }

  const reader = res.body!.getReader();
  const decoder = new TextDecoder();
  let finalResult: ResearchResult | null = null;
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split("\n");
    buffer = lines.pop() ?? "";
    for (const line of lines) {
      if (!line.startsWith("data: ")) continue;
      const json = line.slice(6).trim();
      if (!json) continue;
      try {
        const msg = JSON.parse(json);
        if (msg.type === "token") {
          onToken(msg.delta as string);
        } else if (msg.type === "done") {
          finalResult = msg as unknown as ResearchResult;
        } else if (msg.type === "error") {
          throw new Error(msg.message || "Stream error from server");
        }
      } catch (parseErr) {
        // re-throw real errors, ignore JSON parse failures on malformed lines
        if (parseErr instanceof Error && parseErr.message !== "Unexpected token") {
          throw parseErr;
        }
      }
    }
  }

  if (!finalResult) throw new Error("Stream ended without a result");
  return finalResult;
}

export async function listDocuments(): Promise<{ documents: Document[] }> {
  const res = await fetch(`${API_BASE}/api/documents`, {
    headers: getAuthHeaders(),
  });
  if (!res.ok) throw new Error("Failed to fetch documents");
  return res.json();
}

export async function fetchDocumentKeywords(): Promise<{
  keywords: Record<string, { word: string; count: number }[]>;
}> {
  try {
    const res = await fetch(`${API_BASE}/api/documents/keywords`, {
      headers: getAuthHeaders(),
    });
    if (!res.ok) return { keywords: {} };
    return res.json();
  } catch {
    return { keywords: {} };
  }
}

export async function clearDocuments(): Promise<void> {
  await fetch(`${API_BASE}/api/documents`, {
    method: "DELETE",
    headers: getAuthHeaders(),
  });
}

export async function deleteDocument(
  filename: string
): Promise<{ documents: Document[]; total_chunks: number }> {
  const res = await fetch(
    `${API_BASE}/api/documents/${encodeURIComponent(filename)}`,
    {
      method: "DELETE",
      headers: getAuthHeaders(),
    }
  );
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || "Delete failed");
  }
  return res.json();
}

export async function fetchSessions(limit = 10): Promise<{ sessions: Session[] }> {
  const res = await fetch(`${API_BASE}/api/sessions?limit=${limit}`, {
    headers: getAuthHeaders(),
  });
  if (!res.ok) throw new Error("Failed to fetch sessions");
  return res.json();
}

export async function suggestQuestions(
  question: string,
  answer: string
): Promise<string[]> {
  try {
    const res = await fetch(`${API_BASE}/api/suggest`, {
      method: "POST",
      headers: getAuthHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify({ question, answer }),
    });
    if (!res.ok) return [];
    const data = await res.json();
    return data.questions ?? [];
  } catch {
    return [];
  }
}

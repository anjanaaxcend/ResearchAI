# 🔬 ResearchAI — Citation-Backed Research Assistant

ResearchAI is an interactive research tool designed to analyze private document libraries (PDF, DOCX, and TXT files) and provide precise, hallucination-free answers backed by verifiable source citations. 

It is designed for researchers, students, and professionals who need to extract facts from large documents quickly and with absolute trust.

---

## Key Features

* **Simple Document Upload:** Drag-and-drop your research papers, legal documents, manuals, or notes in PDF, Word (DOCX), or plain text format.
* **Intelligent Q&A:** Ask any research question, and the tool will analyze all uploaded files to formulate a synthesized answer.
* **Verified Sources (Citations):** Every factual claim is cited inline (e.g. `[Source 1]`). Click on any source to view the exact snippet retrieved from your document.
* **Follow-up Suggestions:** Dynamically generates relevant follow-up questions based on the answer to guide your next research steps.
* **Research History:** Tracks your past questions, answers, and confidence levels, allowing you to load and review previous sessions instantly.
* **Markdown Export:** Export your answers and citations as a formatted `.md` file for easy reporting or note-taking.

---

## How This Tool Differs from ChatGPT, Gemini, and Claude

When you upload files to consumer AI platforms like ChatGPT, Gemini, or Claude, they treat the documents as general conversation background. This tool is built specifically as a **trusted document auditor**:

1. **Zero Guesswork (Clickable Proof):** Standard AI chatbots can hallucinate facts that sound correct but are completely made up. This tool strictly restricts the AI to the content of your uploaded files—if the answer isn't in your files, it will tell you. Every fact in the answer includes a clickable source tag that instantly lets you inspect the exact sentence in the document.
2. **Absolute Data Privacy:** General AI chatbots upload your sensitive PDFs or reports to external cloud servers, where they may be stored or used to train their models. This tool keeps your documents private, processing and indexing them locally.
3. **No Page or File Limits:** General chatbots will fail, crash, or start "forgetting" facts if you upload multiple massive documents or manuals. This tool scales easily to handle hundreds of pages because it splits files and only reads the relevant paragraphs needed to answer your specific question.

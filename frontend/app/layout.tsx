import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "ResearchAI — Citation-Backed Research Assistant",
  description:
    "Upload your documents and ask any question. Get precise, citation-backed answers with no hallucinations — only verified facts from your sources.",
  keywords: "AI research, RAG, citations, document Q&A",
  openGraph: {
    title: "ResearchAI — Citation-Backed Answers",
    description: "Citation-backed AI research assistant",
    type: "website",
  },
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <head>
        <link rel="preconnect" href="https://fonts.googleapis.com" />
        <link rel="preconnect" href="https://fonts.gstatic.com" crossOrigin="anonymous" />
        <link
          href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap"
          rel="stylesheet"
        />
      </head>
      <body>{children}</body>
    </html>
  );
}

import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "StreamGuard — Concept Drift & ML Observability",
  description:
    "Real-time data stream monitoring, KS/ECDF statistical drift inspection, and adaptive model healing.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className="dark">
      <body className="min-h-screen bg-[#060a14] text-slate-100 antialiased selection:bg-cyan-500/30">
        {children}
      </body>
    </html>
  );
}

import type { Metadata, Viewport } from "next";
import localFont from "next/font/local";
import type { ReactNode } from "react";
import "katex/dist/katex.min.css";
import "./globals.css";

const sans = localFont({
  src: [
    { path: "../fonts/BeVietnamPro-Regular.ttf", weight: "400" },
    { path: "../fonts/BeVietnamPro-SemiBold.ttf", weight: "600" },
    { path: "../fonts/BeVietnamPro-Bold.ttf", weight: "700" },
  ],
  variable: "--font-sans",
  fallback: ["Segoe UI", "Noto Sans", "system-ui", "sans-serif"],
});

export const metadata: Metadata = { title: "Lớp học săn bẫy đề thi" };
export const viewport: Viewport = { width: "device-width", initialScale: 1, themeColor: "#fcfbf5" };

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="vi" className={sans.variable}>
      <body>{children}</body>
    </html>
  );
}

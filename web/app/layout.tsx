import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "cool-qul · recording",
  description: "Record Arabic syllables and words for training",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}

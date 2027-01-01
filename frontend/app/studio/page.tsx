import type { Metadata } from "next";
import { Studio } from "./Studio.tsx";

export const metadata: Metadata = { title: "Bàn điều khiển buổi phát", robots: { index: false } };

export default function Page() {
  return <Studio />;
}

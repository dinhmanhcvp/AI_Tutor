import type { Metadata } from "next";
import { Stage } from "./Stage.tsx";

export const metadata: Metadata = { title: "Sân khấu" };

export default async function Page({ searchParams }: { searchParams: Promise<Record<string, string | string[] | undefined>> }) {
  const q = await searchParams;
  return <Stage tall={q.layout === "9x16"} demo={q.demo === "1"} />;
}

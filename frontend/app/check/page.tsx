import type { Metadata } from "next";
import { Check } from "./Check.tsx";

export const metadata: Metadata = { title: "3 câu kiểm tra nhanh" };

export default async function Page({ searchParams }: { searchParams: Promise<Record<string, string | string[] | undefined>> }) {
  const { problem_id } = await searchParams;
  const id = typeof problem_id === "string" ? problem_id : "";
  return <Check key={id} problemId={id} />;
}

"use client";

import { useEffect } from "react";

/** Nothing technical on air: show the waiting card and try again by itself. */
export default function StageError({ retry }: { error: Error; retry: () => void }) {
  useEffect(() => {
    const t = setTimeout(retry, 2000);
    return () => clearTimeout(t);
  }, [retry]);
  return <p className="grid-paper flex h-screen items-center justify-center text-center text-[4vw] font-semibold">Các bạn chờ một chút nhé!</p>;
}

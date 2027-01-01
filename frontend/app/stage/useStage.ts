import { useEffect, useRef, useState } from "react";
import { connectDemo } from "../../lib/demo.ts";
import { initialView, StagePlayer } from "../../lib/player.ts";
import { connect } from "../../lib/socket.ts";
import type { Connection } from "../../lib/socket.ts";
import type { StageState } from "../../lib/stage.ts";
import { BrowserAudio } from "./audio.ts";

const SAVED = "stage-board-v1";

function loadBoard(): StageState | null {
  try {
    return JSON.parse(sessionStorage.getItem(SAVED) ?? "null") as StageState | null;
  } catch {
    return null;
  }
}

export function useStage(demo: boolean) {
  const [view, setView] = useState(initialView);
  const mouth = useRef<SVGSVGElement>(null);

  useEffect(() => {
    const audio = new BrowserAudio();
    const saved = demo ? null : loadBoard();
    let line: Connection | null = null;
    const player = new StagePlayer(
      audio,
      (m) => line?.send(m),
      (v) => {
        setView(v);
        if (!demo) sessionStorage.setItem(SAVED, JSON.stringify(player.snapshot()));
      },
    );
    const onMessage = (raw: unknown) => player.receive(raw, performance.now(), saved);
    line = demo ? connectDemo(onMessage) : connect("/ws/stage", { onMessage });

    const timer = setInterval(() => player.tick(performance.now()), 33);
    let frame = 0;
    const talk = (now: number) => {
      // The rehearsal has no sound, so its mouth moves on its own.
      const level = demo ? (player.speaking ? Math.abs(Math.sin(now / 90) * Math.sin(now / 370)) : 0) : audio.level();
      mouth.current?.style.setProperty("--mouth", level.toFixed(2));
      frame = requestAnimationFrame(talk);
    };
    frame = requestAnimationFrame(talk);
    const unlock = () => audio.unlock();
    window.addEventListener("pointerdown", unlock);
    return () => {
      window.removeEventListener("pointerdown", unlock);
      cancelAnimationFrame(frame);
      clearInterval(timer);
      line?.close();
      audio.close();
    };
  }, [demo]);

  return { view, mouth };
}

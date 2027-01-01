/** Plays blocks one after another against the audio clock. No DOM here, so it can be tested. */
import { parseBlock, parseMessage } from "./protocol.ts";
import type { Block } from "./protocol.ts";
import { applyAction, applyEvent, initialStage } from "./stage.ts";
import type { StageState } from "./stage.ts";
import { captionAt, captionChunks } from "./text.ts";

/** Sound that has not moved for this long is treated as broken. The server gives up at duration + 1500 ms. */
export const STALL_MS = 1000;

export interface AudioPort {
  play(url: string, fromMs: number): void;
  stop(): void;
  status(): "loading" | "playing" | "ended" | "failed";
  positionMs(): number;
}

export interface StageView extends StageState {
  caption: string;
  remainingSec: number;
}

interface Current {
  block: Block;
  captions: string[];
  applied: number;
  useAudio: boolean;
  /** When position 0 was, on the wall clock. */
  startedAt: number;
  position: number;
  movedAt: number;
}

/** Steps and the problem are already written on the board; the invitation has its own headline. */
const CAPTION_IS_ON_BOARD = new Set(["board_set_problem", "board_render_step", "board_show_conversion_cta", "board_show_fallback"]);

export const initialView: StageView = { ...initialStage, caption: "", remainingSec: 0 };

export class StagePlayer {
  view: StageView = initialView;
  private state: StageState = initialStage;
  private current: Current | null = null;
  private finishedId: string | null = null;
  private audio: AudioPort;
  private send: (message: string) => void;
  private onView: (view: StageView) => void;

  constructor(audio: AudioPort, send: (message: string) => void, onView: (view: StageView) => void) {
    this.audio = audio;
    this.send = send;
    this.onView = onView;
  }

  get speaking(): boolean {
    return this.current !== null;
  }

  /** After a page reload the server repeats the block but not the board, so the page remembers it. */
  snapshot(): StageState {
    return this.state;
  }

  receive(raw: unknown, now: number, saved: StageState | null = null): void {
    const m = parseMessage(raw);
    if (!m) return;
    if (m.sessionId !== "none" && m.sessionId !== this.state.sessionId) {
      this.halt();
      this.finishedId = null;
      this.state = saved?.sessionId === m.sessionId ? saved : { ...initialStage, sessionId: m.sessionId };
    }
    if (m.event === "TIMELINE_BLOCK") {
      const block = parseBlock(m.payload);
      if (block) this.start(block, now);
    } else {
      const from = m.payload.from_state;
      const muted = m.event === "EMERGENCY_FALLBACK" && m.payload.mute === true;
      // A skip sends no "stop": leaving the state this block belongs to is the only sign of it.
      const left = m.event === "FSM_STATE_CHANGED" && this.current?.block.state === from && m.payload.to_state !== from;
      if (muted || left || m.event === "SESSION_ENDED") this.halt();
      this.state = applyEvent(this.state, m);
    }
    this.tick(now);
  }

  private halt(): void {
    this.audio.stop();
    this.current = null;
  }

  private start(block: Block, now: number): void {
    if (block.elapsedMs > 0) {
      // Repeated because we reconnected: keep talking, or repeat the report that got lost.
      if (this.current?.block.blockId === block.blockId) return;
      if (this.finishedId === block.blockId) return this.report(block.blockId);
    }
    this.halt();
    this.finishedId = null;
    const useAudio = block.audioUrl.startsWith("/media/") && block.elapsedMs < block.durationMs;
    const silent = block.actions.some((a) => CAPTION_IS_ON_BOARD.has(a.tool));
    this.current = {
      block,
      captions: silent ? [] : captionChunks(block.displayText),
      applied: 0,
      useAudio,
      startedAt: now - block.elapsedMs,
      position: block.elapsedMs,
      movedAt: now,
    };
    this.state = { ...this.state, mood: block.mood, fallback: block.state === "SAFE_FALLBACK" ? this.state.fallback : null };
    if (useAudio) this.audio.play(block.audioUrl, block.elapsedMs);
  }

  /** Call often (about 30 times a second). */
  tick(now: number): void {
    const c = this.current;
    if (c) {
      let done = false;
      if (c.useAudio) {
        const status = this.audio.status();
        const position = this.audio.positionMs();
        if (status === "playing" && position > c.position) {
          c.position = position;
          c.movedAt = now;
        }
        done = status === "ended";
        if (status === "failed" || (!done && now - c.movedAt > STALL_MS)) {
          this.audio.stop();
          c.useAudio = false;
        }
      }
      if (!c.useAudio) {
        c.position = Math.max(c.position, now - c.startedAt);
        done = c.position >= c.block.durationMs;
      }
      for (let a = c.block.actions[c.applied]; a && (done || a.offsetMs <= c.position); a = c.block.actions[c.applied]) {
        this.state = applyAction(this.state, a);
        c.applied++;
      }
      if (done) {
        this.halt();
        this.finishedId = c.block.blockId;
        this.report(c.block.blockId);
      }
    }
    this.publish();
  }

  private report(blockId: string): void {
    this.send(JSON.stringify({ event: "BLOCK_PLAYBACK_FINISHED", session_id: this.state.sessionId, payload: { block_id: blockId } }));
  }

  private publish(): void {
    const c = this.current;
    const caption = c ? captionAt(c.captions, c.position / c.block.durationMs) : "";
    // The server sends no poll ticks while a reminder is being spoken, but its countdown still runs.
    const spokenSec = c?.block.state === "COUNTDOWN_POLL" ? Math.floor(c.position / 1000) : 0;
    const remainingSec = Math.max(0, (this.state.poll?.remainingSec ?? 0) - spokenSec);
    const v = this.view;
    const changed = v.caption !== caption || v.remainingSec !== remainingSec || (Object.keys(this.state) as (keyof StageState)[]).some((k) => v[k] !== this.state[k]);
    if (!changed) return;
    this.view = { ...this.state, caption, remainingSec };
    this.onView(this.view);
  }
}

import type { AudioPort } from "../../lib/player.ts";

/** One <audio> element, tapped by an analyser so the mouth can follow the voice. */
export class BrowserAudio implements AudioPort {
  private el = new Audio();
  private ctx = new AudioContext();
  private analyser = this.ctx.createAnalyser();
  private samples = new Uint8Array(256);
  private tapped = false;
  private failed = false;

  constructor() {
    this.analyser.fftSize = 256;
    this.ctx.onstatechange = () => this.tap();
    this.tap();
  }

  /** Only while the context runs: routed through a suspended one, the voice would be silent. */
  private tap(): void {
    if (this.tapped || this.ctx.state !== "running") return;
    this.tapped = true;
    this.ctx.createMediaElementSource(this.el).connect(this.analyser);
    this.analyser.connect(this.ctx.destination);
  }

  /** OBS needs no click; a normal browser tab does. */
  unlock(): void {
    void this.ctx.resume();
  }

  play(url: string, fromMs: number): void {
    this.failed = false;
    this.el.src = url;
    this.el.currentTime = fromMs / 1000;
    this.el.play().catch((e: unknown) => {
      // AbortError belongs to the previous source, replaced before it could start.
      if (!(e instanceof DOMException && e.name === "AbortError")) this.failed = true;
    });
  }

  stop(): void {
    this.el.pause();
  }

  status(): ReturnType<AudioPort["status"]> {
    if (this.failed || this.el.error) return "failed";
    if (this.el.ended) return "ended";
    return !this.el.paused && this.el.readyState >= 2 ? "playing" : "loading";
  }

  positionMs(): number {
    return this.el.currentTime * 1000;
  }

  /** Loudness right now, 0 to 1. */
  level(): number {
    if (!this.tapped || this.el.paused) return 0;
    this.analyser.getByteTimeDomainData(this.samples);
    let sum = 0;
    for (const v of this.samples) sum += ((v - 128) / 128) ** 2;
    return Math.min(1, Math.sqrt(sum / this.samples.length) * 4);
  }

  close(): void {
    this.stop();
    void this.ctx.close();
  }
}

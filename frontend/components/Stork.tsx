import type { Ref } from "react";
import type { Mood } from "../lib/protocol.ts";

/** Thầy Cò: a stork with round glasses and a red pen. `--mouth` (0..1) opens the beak. */
export function Stork({ mood, flip, ref }: { mood: Mood; flip?: boolean; ref?: Ref<SVGSVGElement> }) {
  return (
    <svg ref={ref} viewBox="0 0 400 420" className={`stork mood-${mood}`} style={flip ? { transform: "scaleX(-1)" } : undefined} aria-hidden="true">
      <g fill="none" stroke="#1b2b57" strokeWidth="6" strokeLinecap="round" strokeLinejoin="round">
        {/* tail, body, neck in one line, like a quick pen drawing */}
        <path d="M352 318 L392 300 L380 330 L396 344 L350 352" fill="#1b2b57" />
        <path fill="#fffdf6" d="M232 196 C226 226 196 244 186 282 C172 340 214 398 282 396 C340 394 372 350 356 306 C344 274 306 262 290 232 C282 216 284 200 286 178 Z" />
        {/* bow tie */}
        <path fill="#b91c1c" strokeWidth="5" d="M254 236 L222 218 L224 254 Z M254 236 L288 218 L286 254 Z" />
        <g className="wing wing-far">
          <path fill="#fffdf6" d="M214 282 C176 284 150 300 122 326 C140 330 150 328 160 324 C156 334 150 340 142 348 C172 350 200 340 222 318 Z" />
        </g>
        <g className="head">
          <path fill="#1b2b57" d="M292 92 C316 78 330 80 346 70 C340 90 328 98 314 104 C330 104 340 108 350 104 C340 122 318 126 298 120 Z" />
          <g className="beak-low">
            <path fill="#d97706" d="M206 150 L84 168 C110 178 160 180 212 170 Z" />
          </g>
          <path fill="#f59e0b" d="M206 116 C160 120 110 142 72 162 C120 164 170 160 210 154 Z" />
          <circle cx="250" cy="130" r="58" fill="#fffdf6" />
          <g className="eyes">
            <g className="eye">
              <ellipse cx="228" cy="126" rx="7" ry="10" fill="#1b2b57" stroke="none" />
              <ellipse cx="276" cy="126" rx="7" ry="10" fill="#1b2b57" stroke="none" />
            </g>
            <path className="eye-happy" d="M217 130 Q228 114 239 130 M265 130 Q276 114 287 130" />
          </g>
          <g strokeWidth="5">
            <circle cx="228" cy="126" r="22" />
            <circle cx="276" cy="126" r="22" />
            <path d="M250 122 Q252 118 254 122" />
          </g>
          <path className="brow brow-l" d="M212 92 Q226 84 240 91" />
          <path className="brow brow-r" d="M262 91 Q276 84 290 92" />
        </g>
        <g className="wing wing-near">
          <path fill="#fffdf6" d="M318 286 C286 280 252 288 226 306 C206 320 194 334 186 352 C204 352 214 348 224 342 C222 352 218 360 212 368 C232 366 244 360 254 350 C254 360 252 368 248 376 C284 372 318 346 326 316 Z" />
          <g className="pen">
            <path stroke="#b91c1c" strokeWidth="12" d="M200 366 L150 318" />
            <path strokeWidth="6" d="M143 311 L136 304" />
          </g>
        </g>
      </g>
    </svg>
  );
}

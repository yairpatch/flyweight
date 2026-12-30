import { useEffect, useRef, useState } from "react";
import { dial, feel, READING_DIAL, words } from "../pick";

const RADIUS = 165;
const CENTER = { x: 230, y: 200 };
const FULL = 2 * Math.PI * RADIUS;
const SWEEP = FULL * 0.75;

const still = () => matchMedia("(prefers-reduced-motion: reduce)").matches;

/** Count from the number shown to `target`, easing out. */
export function useCount(target: number, ms = 700): number {
  const [shown, setShown] = useState(target);
  const current = useRef(target);
  useEffect(() => {
    const from = current.current;
    if (from === target) return;
    if (still()) {
      current.current = target;
      setShown(target);
      return;
    }
    let frame = 0;
    const start = performance.now();
    const step = (now: number) => {
      const k = Math.min(1, Math.max(0, (now - start) / ms));
      current.current = k === 1 ? target : from + (target - from) * (1 - (1 - k) ** 3);
      setShown(current.current);
      if (k < 1) frame = requestAnimationFrame(step);
    };
    frame = requestAnimationFrame(step);
    return () => cancelAnimationFrame(frame);
  }, [target, ms]);
  return shown;
}

/** Reply speed as a dial, with the speed people read at marked on it. */
export function Gauge({ tokens, measured }: { tokens: number | null; measured: boolean }) {
  const target = tokens === null ? 0 : words(tokens);
  const count = useCount(target);
  const angle = ((135 + 270 * READING_DIAL) * Math.PI) / 180;
  const point = (r: number) => ({ x: CENTER.x + Math.cos(angle) * r, y: CENTER.y + Math.sin(angle) * r });
  const [inner, outer, label] = [point(RADIUS - 15), point(RADIUS + 26), point(RADIUS + 36)];
  const text = target < 10 && target % 1 ? count.toFixed(1) : String(Math.round(count));
  return (
    <figure className="h-gauge">
      <svg viewBox="-80 10 620 372" role="img"
           aria-label={tokens === null ? "Speed unknown" : `${measured ? "Measured" : "Estimated"} speed: ${target} words a second. ${feel(tokens)}.`}>
        <g transform={`rotate(135 ${CENTER.x} ${CENTER.y})`} fill="none" strokeWidth="20" strokeLinecap="round">
          <circle className="h-gauge__track" cx={CENTER.x} cy={CENTER.y} r={RADIUS} strokeDasharray={`${SWEEP} ${FULL}`} />
          <circle className="h-gauge__fill" cx={CENTER.x} cy={CENTER.y} r={RADIUS}
                  style={{ strokeDasharray: `${tokens === null ? 0 : Math.max(0.5, SWEEP * dial(tokens))}px ${FULL}px`, opacity: tokens === null ? 0 : 1 }} />
        </g>
        <line className="h-gauge__mark" x1={inner.x} y1={inner.y} x2={outer.x} y2={outer.y} strokeWidth="2.5" />
        <text className="h-gauge__small" x={label.x} y={label.y - 4} textAnchor="end" fontSize="15">You read</text>
        <text className="h-gauge__small" x={label.x} y={label.y + 15} textAnchor="end" fontSize="15">this fast</text>
        <text className="h-gauge__number" x={CENTER.x} y="222" textAnchor="middle" fontSize="112">{tokens === null ? "?" : text}</text>
        <text className="h-gauge__small" x={CENTER.x} y="256" textAnchor="middle" fontSize="19">words a second</text>
      </svg>
      <figcaption>
        <b>{tokens === null ? "Run it once to see its speed" : feel(tokens)}</b>
        {tokens !== null && <span>{measured ? "Measured on this computer" : "Estimated from your hardware"} · {Math.round(tokens)} tokens a second</span>}
      </figcaption>
    </figure>
  );
}

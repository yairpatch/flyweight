import { useEffect, useRef, useState } from "react";

export const still = () => matchMedia("(prefers-reduced-motion: reduce)").matches;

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

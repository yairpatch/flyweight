import { useEffect, useState } from "react";
import { still } from "./useCount";
import { WORDS_PER_TOKEN } from "../pick";

const QUESTION = "Why is the sky blue?";
const ANSWER = "Sunlight looks white, but it is a mix of every color. When it enters the air, it runs into countless tiny gas molecules, and they scatter short blue waves far more than long red ones. That scattered blue light then reaches your eyes from every part of the sky, so the whole sky looks blue. At sunset the light has to cross much more air before it gets to you. Most of the blue has been scattered away by then, and what is left is orange and red.";
const WORDS = ANSWER.split(" ");

/** An answer written at the speed this model writes here, to feel the speed. */
export function Sample({ id, tokens, measured, thinks }: { id: string; tokens: number; measured: boolean; thinks: boolean }) {
  const [shown, setShown] = useState(WORDS.length);
  const [again, setAgain] = useState(0);
  useEffect(() => {
    if (still()) {
      setShown(WORDS.length);
      return;
    }
    setShown(0);
    const start = performance.now() + 500;
    const timer = setInterval(() => {
      const n = Math.max(0, Math.min(WORDS.length, Math.floor(((performance.now() - start) / 1000) * tokens * WORDS_PER_TOKEN)));
      setShown(n);
      if (n === WORDS.length) clearInterval(timer);
    }, 40);
    return () => clearInterval(timer);
  }, [id, tokens, again]);
  return (
    <section className="h-sample" aria-label="Example answer">
      <p className="h-sample__question">{QUESTION}</p>
      <div className="h-sample__answer">
        {/* The whole answer holds the space, so nothing moves while it is written. */}
        <p>{ANSWER}</p>
        <p aria-hidden="true">{WORDS.slice(0, shown).join(" ")}{shown < WORDS.length && <i />}</p>
      </div>
      <div className="h-sample__foot">
        <span>Example answer at {measured ? "the speed measured here" : "the speed expected here"}{thinks ? ", after thinking" : ""}</span>
        <button onClick={() => setAgain((n) => n + 1)}>Play again</button>
      </div>
    </section>
  );
}

import { useEffect, useState } from "react";
import { desk, type MonitorData, type RequestRow } from "../api";

export interface Sample { cpu: number | null; util: number | null }

// Kept between visits, so that coming back does not start from nothing.
let history: Sample[] = [];
let requests: RequestRow[] = [];
let lastAt = 0;
let last: MonitorData | null = null;

export interface Live { data: MonitorData | null; history: Sample[]; requests: RequestRow[] }

/** This computer and the engine, every two seconds while `on`. */
export function useMonitor(on = true): Live {
  const [live, setLive] = useState<Live>({ data: last, history, requests });
  useEffect(() => {
    if (!on) return undefined;
    let stop = false;
    let timer = 0;
    const tick = async () => {
      try {
        const data = await desk<MonitorData>(`/api/monitor?since=${lastAt}`);
        if (stop) return;
        last = data;
        history = [...history, { cpu: data.system.cpu, util: data.system.gpus[0]?.util ?? null }].slice(-150);
        const fresh = data.requests.filter((r) => r.at > lastAt);
        if (fresh.length) {
          requests = [...requests, ...fresh].slice(-300);
          lastAt = fresh[fresh.length - 1].at;
        }
        setLive({ data, history, requests });
      } catch {
        /* next tick */
      }
      if (!stop) timer = window.setTimeout(tick, 2000);
    };
    void tick();
    return () => { stop = true; window.clearTimeout(timer); };
  }, [on]);
  return live;
}

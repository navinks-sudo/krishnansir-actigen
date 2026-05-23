import { useEffect, useState } from "react";
import { Loader2 } from "lucide-react";

interface Props {
  /** Toggle visibility — typically the `busy` flag of the parent QC panel. */
  busy: boolean;
  /** Stage label shown to the operator, e.g. "Doc Class", "Index Genius", "Abstractor", "Lingua AI". */
  label: string;
  /** Optional explainer rendered under the headline, e.g. "Asking Gemini to classify the OCR text…". */
  detail?: string;
  /** Optional colour key — picks the surrounding tint to match the stage. */
  tone?: "violet" | "emerald" | "sky" | "amber" | "rose";
}

const TONES = {
  violet: "border-violet-200 bg-violet-50/80 text-violet-900",
  emerald: "border-emerald-200 bg-emerald-50/80 text-emerald-900",
  sky: "border-sky-200 bg-sky-50/80 text-sky-900",
  amber: "border-amber-200 bg-amber-50/80 text-amber-900",
  rose: "border-rose-200 bg-rose-50/80 text-rose-900",
} as const;

/**
 * Animated status banner shown while a stage runner (POST /api/pipeline/:id/<stage>)
 * is in flight. Surfaces the elapsed time so operators can tell the difference between
 * "Gemini is thinking" (10–60 s) and "something is hung" (no progress in minutes).
 *
 * Used by QCClassify / QCIndex / QCAbstract / QCLingua — the lightweight stages where
 * a single API call holds the request open. QCOcr and QCEnhancement have their own
 * per-page / streaming progress widgets and don't need this.
 */
export default function RerunStatus({ busy, label, detail, tone = "violet" }: Props) {
  const [elapsed, setElapsed] = useState(0);

  useEffect(() => {
    if (!busy) {
      setElapsed(0);
      return;
    }
    const t0 = Date.now();
    setElapsed(0);
    const id = window.setInterval(() => {
      setElapsed(Math.floor((Date.now() - t0) / 1000));
    }, 250);
    return () => window.clearInterval(id);
  }, [busy]);

  if (!busy) return null;

  const fmt = (s: number) => (s < 60 ? `${s}s` : `${Math.floor(s / 60)}m ${s % 60}s`);
  const isSlow = elapsed >= 90;

  return (
    <div
      role="status"
      aria-live="polite"
      className={`rounded-lg border px-3 py-2 text-sm flex items-center gap-3 shadow-sm ${TONES[tone]}`}
    >
      <Loader2 className="w-4 h-4 animate-spin shrink-0" />
      <div className="min-w-0 flex-1">
        <div className="flex items-baseline gap-2 flex-wrap">
          <span className="font-semibold">Re-running {label}…</span>
          <span className="font-mono text-[11px] tabular-nums opacity-75">{fmt(elapsed)} elapsed</span>
        </div>
        <div className="text-[11px] opacity-80 leading-snug mt-0.5">
          {detail ?? "Gemini call in flight — the panel will update as soon as the response lands."}
          {isSlow && (
            <span className="ml-1 font-semibold">
              Taking longer than usual — dense pages can run up to 3 minutes.
            </span>
          )}
        </div>
      </div>
    </div>
  );
}

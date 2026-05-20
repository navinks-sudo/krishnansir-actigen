import { useMemo, useState } from "react";
import { OcrBoxT, OcrCharT } from "../lib/api";

interface Props {
  boxes: OcrBoxT[];
  /** Cap how many words to render — keeps very dense pages snappy. */
  limit?: number;
}

type Bucket = "high" | "mid" | "low";

function bucketOf(c: number): Bucket {
  if (c >= 0.85) return "high";
  if (c >= 0.6) return "mid";
  return "low";
}

const COLORS: Record<Bucket, { bg: string; text: string; ring: string; chip: string; dot: string; label: string }> = {
  high: {
    bg: "bg-emerald-100",
    text: "text-emerald-900",
    ring: "ring-emerald-300",
    chip: "bg-emerald-50 border-emerald-300 text-emerald-800",
    dot: "bg-emerald-500",
    label: "≥85% confident",
  },
  mid: {
    bg: "bg-amber-100",
    text: "text-amber-900",
    ring: "ring-amber-300",
    chip: "bg-amber-50 border-amber-300 text-amber-800",
    dot: "bg-amber-500",
    label: "60–85%",
  },
  low: {
    bg: "bg-rose-100",
    text: "text-rose-900",
    ring: "ring-rose-300",
    chip: "bg-rose-50 border-rose-300 text-rose-800",
    dot: "bg-rose-500",
    label: "<60% — review",
  },
};

/** Character-level confidence strip.
 *
 * When the OCR engine returned real per-char scores (Gemini Vision), each tile is
 * coloured by that character's own confidence and a tooltip shows `<char> · NN%`.
 * Falls back to a synthetic per-char wobble derived from the word confidence so
 * the strip still renders for engines that only emit word-level scores. */
function CharStrip({
  text,
  confidence,
  chars,
}: {
  text: string;
  confidence: number;
  chars?: OcrCharT[] | null;
}) {
  const real = chars && chars.length > 0;
  const items: { char: string; conf: number; real: boolean }[] = real
    ? chars!.map((c) => ({ char: c.char, conf: c.confidence, real: true }))
    : Array.from(text).map((ch, i) => {
        const wobble = ((i * 37) % 30) / 100 - 0.15;
        const c = Math.max(0, Math.min(1, confidence * (1 + wobble * (1 - confidence))));
        return { char: ch, conf: c, real: false };
      });
  return (
    <div className="mt-0.5 flex h-1.5 gap-[1px] overflow-hidden rounded-sm">
      {items.map((it, i) => {
        const b = bucketOf(it.conf);
        const bgClass =
          b === "high" ? "bg-emerald-400/80" : b === "mid" ? "bg-amber-400/80" : "bg-rose-400/80";
        return (
          <div
            key={i}
            className={`flex-1 ${bgClass}`}
            title={`${it.real ? "" : "(approx) "}'${it.char}' · ${(it.conf * 100).toFixed(1)}%`}
          />
        );
      })}
    </div>
  );
}

export default function OcrConfidenceHeatmap({ boxes, limit = 1500 }: Props) {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const usable = useMemo(
    () =>
      (boxes || [])
        .filter((b) => (b?.text || "").trim() && typeof b.confidence === "number" && b.confidence >= 0)
        .slice(0, limit),
    [boxes, limit],
  );

  const stats = useMemo(() => {
    const buckets = { high: 0, mid: 0, low: 0 };
    let sum = 0;
    const charBuckets = { high: 0, mid: 0, low: 0 };
    let charSum = 0;
    let charCount = 0;
    let wordsWithChars = 0;
    let handwritten = 0;
    let stamps = 0;
    for (const b of usable) {
      buckets[bucketOf(b.confidence)] += 1;
      sum += b.confidence;
      if (b.kind === "handwritten") handwritten += 1;
      else if (b.kind === "stamp") stamps += 1;
      if (b.chars && b.chars.length > 0) {
        wordsWithChars += 1;
        for (const ch of b.chars) {
          charBuckets[bucketOf(ch.confidence)] += 1;
          charSum += ch.confidence;
          charCount += 1;
        }
      }
    }
    const n = usable.length || 1;
    return {
      ...buckets,
      avg: sum / n,
      count: usable.length,
      charAvg: charCount ? charSum / charCount : 0,
      charCount,
      charHigh: charBuckets.high,
      charMid: charBuckets.mid,
      charLow: charBuckets.low,
      wordsWithChars,
      handwritten,
      stamps,
    };
  }, [usable]);

  if (!usable.length) {
    return (
      <div className="rounded-lg border border-dashed border-ink-200 bg-ink-50/50 p-4 text-center text-xs text-ink-500">
        No per-word confidence available for this page yet. Re-run <strong>OCR</strong> to generate it.
      </div>
    );
  }

  const avgPct = Math.round(stats.avg * 100);
  const charAvgPct = Math.round(stats.charAvg * 100);
  const total = stats.count;
  const hasCharLevel = stats.charCount > 0;

  return (
    <div className="space-y-3">
      <div className="flex items-center justify-between gap-3 flex-wrap">
        <div className="flex items-center gap-2 flex-wrap">
          <span className="chip border border-violet-200 bg-violet-50 text-violet-800">
            Word · avg {avgPct}%
          </span>
          {hasCharLevel && (
            <span className="chip border border-indigo-200 bg-indigo-50 text-indigo-800" title={`${stats.charCount} characters scored across ${stats.wordsWithChars} words`}>
              Char · avg {charAvgPct}% ({stats.charCount} chars)
            </span>
          )}
          {stats.handwritten > 0 && (
            <span
              className="chip border border-purple-300 bg-purple-50 text-purple-900"
              title="Handwritten archival annotations detected by Gemini Vision — e.g. '5th Session', '2-3-19', '(IV)-A-(V)'. Index Genius extracts these into Session / Filing Date / Reference Code."
            >
              ✍ {stats.handwritten} handwritten
            </span>
          )}
          {stats.stamps > 0 && (
            <span className="chip border border-fuchsia-200 bg-fuchsia-50 text-fuchsia-900" title="Inked rubber-stamp impressions">
              ◉ {stats.stamps} stamps
            </span>
          )}
          <span className="chip border border-emerald-200 bg-emerald-50 text-emerald-800">
            {stats.high} high
          </span>
          <span className="chip border border-amber-200 bg-amber-50 text-amber-800">
            {stats.mid} mid
          </span>
          <span className="chip border border-rose-200 bg-rose-50 text-rose-800">
            {stats.low} low
          </span>
          <span className="text-[11px] text-ink-500">· {total} words</span>
        </div>
        <div className="flex items-center gap-2 text-[11px] text-ink-600">
          {(["high", "mid", "low"] as Bucket[]).map((b) => (
            <span key={b} className="inline-flex items-center gap-1">
              <span className={`inline-block h-2 w-2 rounded-full ${COLORS[b].dot}`} />
              {COLORS[b].label}
            </span>
          ))}
        </div>
      </div>

      {/* Confidence histogram bar — each segment is a word, drawn left→right in OCR order. */}
      <div className="flex h-2 w-full overflow-hidden rounded-full border border-ink-100 bg-ink-50">
        {usable.map((b, i) => {
          const bk = bucketOf(b.confidence);
          const cls =
            bk === "high" ? "bg-emerald-400" : bk === "mid" ? "bg-amber-400" : "bg-rose-400";
          const isHover = hoverIdx === i;
          return (
            <div
              key={`bar-${i}`}
              className={`${cls} h-full ${isHover ? "ring-2 ring-violet-500" : ""}`}
              style={{ flex: "1 1 0", minWidth: "1px" }}
              onMouseEnter={() => setHoverIdx(i)}
              onMouseLeave={() => setHoverIdx((h) => (h === i ? null : h))}
              title={`#${i + 1} "${b.text}" — ${(b.confidence * 100).toFixed(1)}%`}
            />
          );
        })}
      </div>

      {/* Word grid — each word is a tile; hover shows char-level confidence strip + tooltip. */}
      <div className="rounded-xl border border-ink-100 bg-white p-3">
        <div className="flex flex-wrap gap-1.5">
          {usable.map((b, i) => {
            const bk = bucketOf(b.confidence);
            const c = COLORS[bk];
            const pct = Math.round(b.confidence * 100);
            const isHover = hoverIdx === i;
            const isHandwritten = b.kind === "handwritten";
            const isStamp = b.kind === "stamp";
            const kindBadge = isHandwritten ? "✍" : isStamp ? "◉" : null;
            return (
              <div
                key={`w-${i}`}
                onMouseEnter={() => setHoverIdx(i)}
                onMouseLeave={() => setHoverIdx((h) => (h === i ? null : h))}
                className={`group relative cursor-default select-text rounded-md px-1.5 py-0.5 text-[13px] font-mono leading-snug ring-1 transition ${c.bg} ${c.text} ${c.ring} ${
                  isHandwritten ? "italic underline decoration-purple-400 decoration-2 underline-offset-2" : ""
                } ${
                  isStamp ? "ring-fuchsia-400" : ""
                } ${
                  isHover ? "ring-2 ring-violet-500 z-10" : ""
                }`}
                title={`"${b.text}" — ${pct}% confident${isHandwritten ? " (handwritten)" : isStamp ? " (stamp)" : ""}`}
              >
                <div className="whitespace-pre">
                  {kindBadge && (
                    <span
                      className={`mr-1 text-[9px] ${isHandwritten ? "text-purple-700" : "text-fuchsia-700"}`}
                      aria-hidden
                    >
                      {kindBadge}
                    </span>
                  )}
                  {b.text}
                </div>
                <CharStrip text={b.text} confidence={b.confidence} chars={b.chars} />
                {isHover && (
                  <div className="pointer-events-none absolute -top-1 left-1/2 -translate-x-1/2 -translate-y-full rounded-md border border-zinc-200 bg-white px-2 py-1 text-[10px] font-sans text-ink-800 shadow-lg whitespace-nowrap z-20">
                    <div className="flex items-center gap-1.5">
                      <span className="font-mono">{b.text}</span>
                      <span className="text-ink-300">·</span>
                      <span className={`font-semibold ${c.text}`}>word {pct}%</span>
                      {isHandwritten && (
                        <span className="ml-1 rounded-full bg-purple-100 px-1.5 py-0.5 text-[9px] font-semibold text-purple-900">handwritten</span>
                      )}
                      {isStamp && (
                        <span className="ml-1 rounded-full bg-fuchsia-100 px-1.5 py-0.5 text-[9px] font-semibold text-fuchsia-900">stamp</span>
                      )}
                    </div>
                    {b.chars && b.chars.length > 0 && (
                      <div className="mt-1 flex flex-wrap gap-1 font-mono text-[10px]">
                        {b.chars.map((ch, j) => {
                          const cb = bucketOf(ch.confidence);
                          const cls =
                            cb === "high" ? "text-emerald-700" : cb === "mid" ? "text-amber-700" : "text-rose-700";
                          return (
                            <span key={j} className={`tabular-nums ${cls}`}>
                              {ch.char === " " ? "␣" : ch.char}{" "}
                              <span className="opacity-70">{Math.round(ch.confidence * 100)}%</span>
                            </span>
                          );
                        })}
                      </div>
                    )}
                  </div>
                )}
              </div>
            );
          })}
        </div>
        {boxes && boxes.length > limit && (
          <p className="mt-2 text-[11px] text-ink-500">
            Showing the first {limit.toLocaleString()} of {boxes.length.toLocaleString()} words for performance.
          </p>
        )}
      </div>
    </div>
  );
}

'use client';

import { Job } from '@prisma/client';
import { useEffect, useState } from 'react';
import { apiClient } from '@/utils/api';
import { Finding, FindingLevel } from '@/utils/preflight';
import { RunSummary } from '@/utils/runAnalysis';
import { LuTriangleAlert, LuCircleAlert, LuInfo, LuCircleCheck, LuLoader, LuStar, LuThumbsUp, LuThumbsDown, LuScanFace } from 'react-icons/lu';

interface Props {
  job: Job;
}

const levelMeta: Record<FindingLevel, { icon: React.ReactNode; ring: string; text: string; label: string }> = {
  error: { icon: <LuCircleAlert />, ring: 'border-rose-500/40 bg-rose-500/5', text: 'text-rose-400', label: 'Problem' },
  warning: { icon: <LuTriangleAlert />, ring: 'border-amber-500/40 bg-amber-500/5', text: 'text-amber-400', label: 'Warning' },
  info: { icon: <LuInfo />, ring: 'border-sky-500/40 bg-sky-500/5', text: 'text-sky-400', label: 'Note' },
  ok: { icon: <LuCircleCheck />, ring: 'border-emerald-500/40 bg-emerald-500/5', text: 'text-emerald-400', label: 'OK' },
};

interface RunRating {
  score?: number | null;
  likeness?: 'good' | 'bad' | null;
  notes?: string;
  rated_at?: string;
}

function fmtDuration(sec: number | null): string {
  if (sec == null) return '—';
  const s = Math.floor(sec);
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  if (h > 0) return `${h}h ${String(m).padStart(2, '0')}m`;
  if (m > 0) return `${m}m ${String(s % 60).padStart(2, '0')}s`;
  return `${s}s`;
}

export default function JobAnalysis({ job }: Props) {
  const [loading, setLoading] = useState(true);
  const [summary, setSummary] = useState<RunSummary | null>(null);
  const [findings, setFindings] = useState<Finding[]>([]);
  const [rating, setRating] = useState<RunRating>({});
  const [saving, setSaving] = useState(false);
  const [saved, setSaved] = useState(false);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    Promise.all([
      apiClient.get(`/api/jobs/${job.id}/analysis`).then(r => r.data).catch(() => null),
      apiClient.get(`/api/jobs/${job.id}/rating`).then(r => r.data).catch(() => null),
    ]).then(([analysis, ratingResp]) => {
      if (cancelled) return;
      if (analysis) {
        setSummary(analysis.summary ?? null);
        setFindings(analysis.findings ?? []);
      }
      if (ratingResp?.rating) setRating(ratingResp.rating);
      setLoading(false);
    });
    return () => {
      cancelled = true;
    };
  }, [job.id]);

  const saveRating = async (next: RunRating) => {
    setRating(next);
    setSaving(true);
    setSaved(false);
    try {
      const resp = await apiClient.post(`/api/jobs/${job.id}/rating`, next);
      if (resp.data?.rating) setRating(resp.data.rating);
      setSaved(true);
      setTimeout(() => setSaved(false), 2000);
    } catch {
      // best-effort; leave optimistic state
    } finally {
      setSaving(false);
    }
  };

  if (loading) {
    return (
      <div className="flex items-center justify-center gap-2 text-gray-400 py-16">
        <LuLoader className="animate-spin" /> Analyzing this run…
      </div>
    );
  }

  return (
    <div className="max-w-4xl mx-auto px-4 space-y-6">
      {/* Summary tiles */}
      <div>
        <h2 className="text-gray-100 text-lg font-medium mb-3">Run summary</h2>
        {summary && summary.sampleCount > 0 ? (
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
            <Stat label="Speed" value={summary.secPerStep != null ? `${summary.secPerStep.toFixed(1)} s/step` : '—'} />
            <Stat label="Elapsed" value={fmtDuration(summary.elapsedSec)} sub={summary.stepsCovered != null ? `${summary.stepsCovered} steps` : undefined} />
            <Stat
              label="Peak VRAM"
              value={summary.vramPeakPct != null ? `${summary.vramPeakPct.toFixed(0)}%` : '—'}
              sub={summary.vramPeakGB != null && summary.vramTotalGB != null ? `${summary.vramPeakGB.toFixed(1)}/${summary.vramTotalGB.toFixed(0)} GB` : undefined}
            />
            <Stat label="GPU util (mean)" value={summary.gpuMeanPct != null ? `${summary.gpuMeanPct.toFixed(0)}%` : '—'} sub={summary.gpuP90Pct != null ? `p90 ${summary.gpuP90Pct.toFixed(0)}%` : undefined} />
            <Stat label="Peak RAM" value={summary.ramPeakPct != null ? `${summary.ramPeakPct.toFixed(0)}%` : '—'} sub={summary.procRamPeakGB != null ? `proc ${summary.procRamPeakGB.toFixed(1)} GB` : undefined} />
            <Stat label="CPU (mean)" value={summary.cpuMeanPct != null ? `${summary.cpuMeanPct.toFixed(0)}%` : '—'} />
            <Stat label="Loss (mean)" value={summary.lossFirst != null && summary.lossLast != null ? `${summary.lossFirst.toFixed(3)} → ${summary.lossLast.toFixed(3)}` : '—'} sub={summary.lossDeltaPct != null ? `${summary.lossDeltaPct >= 0 ? '+' : ''}${summary.lossDeltaPct.toFixed(1)}%` : undefined} />
            <Stat label="Samples" value={String(summary.sampleCount)} sub="telemetry rows" />
          </div>
        ) : (
          <div className="text-sm text-gray-400">No telemetry recorded yet for this run.</div>
        )}
      </div>

      {/* Findings */}
      {findings.length > 0 && (
        <div className="space-y-3">
          <h2 className="text-gray-100 text-lg font-medium">What the logs show</h2>
          {findings.map(f => {
            const meta = levelMeta[f.level];
            return (
              <div key={f.id} className={`rounded-lg border p-3 ${meta.ring}`}>
                <div className="flex items-start gap-2">
                  <span className={`mt-0.5 ${meta.text}`}>{meta.icon}</span>
                  <div className="flex-1 min-w-0">
                    <div className="flex items-center gap-2">
                      <span className={`text-xs uppercase tracking-wide ${meta.text}`}>{meta.label}</span>
                      <span className="text-gray-100 text-sm font-medium">{f.title}</span>
                    </div>
                    <p className="text-sm text-gray-300 mt-1 leading-relaxed">{f.detail}</p>
                    {(f.setting || f.current || f.recommended) && (
                      <div className="mt-2 flex flex-wrap gap-x-6 gap-y-1 text-xs">
                        {f.setting && <span className="text-gray-500">Setting: <span className="text-gray-300 font-mono">{f.setting}</span></span>}
                        {f.current != null && <span className="text-gray-500">This run: <span className="text-amber-300 font-mono">{f.current}</span></span>}
                        {f.recommended != null && <span className="text-gray-500">Try: <span className="text-emerald-300 font-mono">{f.recommended}</span></span>}
                      </div>
                    )}
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      )}

      {/* Likeness vs dataset (automatic) */}
      <LikenessPanel job={job} />

      {/* Rating */}
      <div className="rounded-lg border border-gray-700 bg-gray-800/40 p-4">
        <h2 className="text-gray-100 text-lg font-medium">Rate this run</h2>
        <p className="text-sm text-gray-400 mt-1 mb-3">
          Loss and utilization can&apos;t tell whether the output is actually good — only you can. Your rating is the missing signal that lets
          future runs be compared and better settings learned over time.
        </p>

        <div className="flex flex-wrap items-center gap-6">
          {/* Stars */}
          <div className="flex items-center gap-2">
            <span className="text-xs text-gray-500 uppercase tracking-wide w-16">Quality</span>
            <div className="flex items-center gap-1">
              {[1, 2, 3, 4, 5].map(n => (
                <button
                  key={n}
                  type="button"
                  onClick={() => saveRating({ ...rating, score: n })}
                  className="p-0.5"
                  title={`${n} star${n > 1 ? 's' : ''}`}
                >
                  <LuStar className={`w-5 h-5 ${rating.score != null && n <= rating.score ? 'fill-amber-400 text-amber-400' : 'text-gray-600 hover:text-gray-400'}`} />
                </button>
              ))}
            </div>
          </div>

          {/* Likeness */}
          <div className="flex items-center gap-2">
            <span className="text-xs text-gray-500 uppercase tracking-wide w-16">Likeness</span>
            <button
              type="button"
              onClick={() => saveRating({ ...rating, likeness: rating.likeness === 'good' ? null : 'good' })}
              className={`flex items-center gap-1 px-2 py-1 rounded-md text-sm border ${rating.likeness === 'good' ? 'border-emerald-500/50 bg-emerald-500/10 text-emerald-300' : 'border-gray-700 text-gray-400 hover:text-gray-200'}`}
            >
              <LuThumbsUp className="w-4 h-4" /> Good
            </button>
            <button
              type="button"
              onClick={() => saveRating({ ...rating, likeness: rating.likeness === 'bad' ? null : 'bad' })}
              className={`flex items-center gap-1 px-2 py-1 rounded-md text-sm border ${rating.likeness === 'bad' ? 'border-rose-500/50 bg-rose-500/10 text-rose-300' : 'border-gray-700 text-gray-400 hover:text-gray-200'}`}
            >
              <LuThumbsDown className="w-4 h-4" /> Bad
            </button>
          </div>

          <div className="text-xs text-gray-500 ml-auto">
            {saving ? 'Saving…' : saved ? 'Saved ✓' : rating.rated_at ? `Rated ${new Date(rating.rated_at).toLocaleString()}` : 'Not rated yet'}
          </div>
        </div>

        {/* Notes */}
        <textarea
          value={rating.notes ?? ''}
          onChange={e => setRating({ ...rating, notes: e.target.value })}
          onBlur={() => saveRating(rating)}
          placeholder="Optional notes — what worked, what didn't, anything to remember for next time."
          className="mt-3 w-full h-20 rounded-md bg-gray-900 border border-gray-700 text-sm text-gray-200 p-2 resize-y focus:outline-none focus:border-gray-500"
        />
      </div>
    </div>
  );
}

function Stat({ label, value, sub }: { label: string; value: string; sub?: string }) {
  return (
    <div className="rounded-lg border border-gray-700 bg-gray-800/40 p-3">
      <div className="text-[10px] text-gray-500 uppercase tracking-wide">{label}</div>
      <div className="text-gray-100 text-lg font-medium mt-0.5">{value}</div>
      {sub && <div className="text-[11px] text-gray-500 mt-0.5">{sub}</div>}
    </div>
  );
}

// --------------------------------------------------------------------------- //
// Likeness: automatic resemblance of generated samples to the training dataset.
// A supporting signal — embedding similarity, not a verdict — that complements
// the manual rating and shows a resemblance-over-steps trend loss cannot.
// --------------------------------------------------------------------------- //
interface LikenessStep {
  step: number;
  n_samples: number;
  face_sim: number | null;
  face_sim_n: number;
  clip_sim: number | null;
}
interface LikenessResult {
  device: string;
  face_available: boolean;
  clip_available: boolean;
  dataset_count: number;
  dataset_faces: number;
  steps: LikenessStep[];
  latest: { step: number; face_sim: number | null; clip_sim: number | null } | null;
  generated_at?: string;
}

// Rough, clearly-labeled bands. Face (ArcFace cosine) and CLIP (ViT-B/32 cosine)
// sit on different scales, so they get different thresholds.
function faceBand(v: number | null): { label: string; cls: string } {
  if (v == null) return { label: '—', cls: 'text-gray-500' };
  if (v >= 0.5) return { label: 'strong', cls: 'text-emerald-400' };
  if (v >= 0.35) return { label: 'moderate', cls: 'text-amber-400' };
  return { label: 'weak', cls: 'text-rose-400' };
}
function clipBand(v: number | null): { label: string; cls: string } {
  if (v == null) return { label: '—', cls: 'text-gray-500' };
  if (v >= 0.75) return { label: 'strong', cls: 'text-emerald-400' };
  if (v >= 0.6) return { label: 'moderate', cls: 'text-amber-400' };
  return { label: 'weak', cls: 'text-rose-400' };
}

function LikenessPanel({ job }: { job: Job }) {
  const [result, setResult] = useState<LikenessResult | null>(null);
  const [loading, setLoading] = useState(true);
  const [running, setRunning] = useState(false);
  const [progress, setProgress] = useState<string>('');
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    apiClient
      .get(`/api/jobs/${job.id}/likeness`)
      .then(r => r.data?.result ?? null)
      .catch(() => null)
      .then(res => {
        if (!cancelled) {
          setResult(res);
          setLoading(false);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [job.id]);

  const run = async () => {
    setRunning(true);
    setError(null);
    setProgress('Starting…');
    try {
      const resp = await fetch(`/api/jobs/${job.id}/likeness`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ device: 'cpu' }),
      });
      if (!resp.ok || !resp.body) {
        const msg = await resp.json().catch(() => ({}));
        throw new Error(msg?.error || `Request failed (${resp.status})`);
      }
      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        let nl: number;
        while ((nl = buffer.indexOf('\n\n')) >= 0) {
          const chunk = buffer.slice(0, nl).trim();
          buffer = buffer.slice(nl + 2);
          if (!chunk.startsWith('data:')) continue;
          const json = chunk.slice(chunk.indexOf('data:') + 5).trim();
          try {
            const evt = JSON.parse(json);
            if (evt.type === 'progress') {
              if (evt.message) setProgress(evt.message);
              else if (evt.phase === 'dataset' && evt.total) setProgress(`Embedding dataset ${evt.done}/${evt.total}…`);
              else if (evt.phase === 'samples' && evt.total) setProgress(`Scoring samples ${evt.done}/${evt.total}…`);
            } else if (evt.type === 'result') {
              setResult(evt as LikenessResult);
            } else if (evt.type === 'error') {
              setError(evt.message || 'Comparison failed');
            }
          } catch {
            /* ignore */
          }
        }
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Comparison failed');
    } finally {
      setRunning(false);
      setProgress('');
    }
  };

  const latest = result?.latest ?? null;
  const fb = faceBand(latest?.face_sim ?? null);
  const cb = clipBand(latest?.clip_sim ?? null);

  return (
    <div className="rounded-lg border border-gray-700 bg-gray-800/40 p-4">
      <div className="flex items-start justify-between gap-3">
        <div>
          <h2 className="text-gray-100 text-lg font-medium flex items-center gap-2">
            <LuScanFace className="text-sky-400" /> Likeness vs dataset
          </h2>
          <p className="text-sm text-gray-400 mt-1">
            Compares generated samples against your dataset images by embedding similarity. Face score uses ArcFace identity (best for
            people/characters); CLIP score is general visual match. Runs on CPU so it won&apos;t disturb a running job. A supporting signal, not a
            verdict — final judgement is still yours below.
          </p>
        </div>
        <button
          type="button"
          onClick={run}
          disabled={running}
          className="shrink-0 flex items-center gap-2 px-3 py-1.5 rounded-md text-sm border border-sky-500/50 bg-sky-500/10 text-sky-300 hover:bg-sky-500/20 disabled:opacity-50"
        >
          {running ? <LuLoader className="animate-spin w-4 h-4" /> : <LuScanFace className="w-4 h-4" />}
          {running ? 'Measuring…' : result ? 'Re-measure' : 'Measure likeness'}
        </button>
      </div>

      {running && progress && <div className="mt-3 text-xs text-gray-400">{progress}</div>}
      {error && <div className="mt-3 text-sm text-rose-400">{error}</div>}

      {loading && !result ? (
        <div className="mt-3 text-sm text-gray-500">Checking for a previous measurement…</div>
      ) : result ? (
        <div className="mt-4 space-y-4">
          {/* Latest-step headline */}
          <div className="grid grid-cols-2 sm:grid-cols-3 gap-3">
            <div className="rounded-lg border border-gray-700 bg-gray-900/40 p-3">
              <div className="text-[10px] text-gray-500 uppercase tracking-wide">Face identity</div>
              <div className={`text-lg font-medium mt-0.5 ${fb.cls}`}>
                {latest?.face_sim != null ? latest.face_sim.toFixed(3) : '—'}
              </div>
              <div className="text-[11px] text-gray-500 mt-0.5">{result.face_available ? `${fb.label} · latest step` : 'no faces in dataset'}</div>
            </div>
            <div className="rounded-lg border border-gray-700 bg-gray-900/40 p-3">
              <div className="text-[10px] text-gray-500 uppercase tracking-wide">CLIP visual</div>
              <div className={`text-lg font-medium mt-0.5 ${cb.cls}`}>
                {latest?.clip_sim != null ? latest.clip_sim.toFixed(3) : '—'}
              </div>
              <div className="text-[11px] text-gray-500 mt-0.5">{result.clip_available ? `${cb.label} · latest step` : 'CLIP unavailable'}</div>
            </div>
            <div className="rounded-lg border border-gray-700 bg-gray-900/40 p-3">
              <div className="text-[10px] text-gray-500 uppercase tracking-wide">Compared against</div>
              <div className="text-lg font-medium mt-0.5 text-gray-200">{result.dataset_count} imgs</div>
              <div className="text-[11px] text-gray-500 mt-0.5">{result.dataset_faces} with a face</div>
            </div>
          </div>

          {/* Per-step trend */}
          {result.steps.length > 1 && (
            <div>
              <div className="text-xs text-gray-500 uppercase tracking-wide mb-2">Resemblance over steps</div>
              <LikenessTrend steps={result.steps} />
            </div>
          )}

          {result.generated_at && (
            <div className="text-[11px] text-gray-600">Measured {new Date(result.generated_at).toLocaleString()} · device {result.device}</div>
          )}
        </div>
      ) : (
        !running && <div className="mt-3 text-sm text-gray-500">No measurement yet. Run it once samples exist for this job.</div>
      )}
    </div>
  );
}

function LikenessTrend({ steps }: { steps: LikenessStep[] }) {
  // Simple horizontal bars per step; face and CLIP on their own [0,1]-ish scale.
  const rows = steps.map(s => ({
    step: s.step,
    face: s.face_sim,
    clip: s.clip_sim,
  }));
  return (
    <div className="space-y-1.5">
      <div className="flex items-center gap-3 text-[11px] text-gray-500">
        <span className="flex items-center gap-1"><span className="w-2 h-2 rounded-sm bg-emerald-400/70" /> face</span>
        <span className="flex items-center gap-1"><span className="w-2 h-2 rounded-sm bg-sky-400/70" /> clip</span>
      </div>
      {rows.map(r => (
        <div key={r.step} className="flex items-center gap-2 text-xs">
          <div className="w-16 text-right text-gray-500 font-mono">{r.step}</div>
          <div className="flex-1 space-y-1">
            <Bar value={r.face} color="bg-emerald-400/70" />
            <Bar value={r.clip} color="bg-sky-400/70" />
          </div>
          <div className="w-28 text-right font-mono text-gray-400">
            {r.face != null ? r.face.toFixed(2) : '—'} / {r.clip != null ? r.clip.toFixed(2) : '—'}
          </div>
        </div>
      ))}
    </div>
  );
}

function Bar({ value, color }: { value: number | null; color: string }) {
  const pct = value == null ? 0 : Math.max(0, Math.min(100, value * 100));
  return (
    <div className="h-1.5 rounded-sm bg-gray-700/60 overflow-hidden">
      <div className={`h-full ${color}`} style={{ width: `${pct}%` }} />
    </div>
  );
}

'use client';

import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Modal } from '@/components/Modal';
import { LuScan, LuLoader, LuCrop, LuRotateCcw, LuSparkles } from 'react-icons/lu';

export interface CropImage {
  path: string;
  width: number;
  height: number;
}

interface Rect {
  x: number;
  y: number;
  w: number;
  h: number;
}

type DragMode = 'move' | 'n' | 's' | 'e' | 'w' | 'ne' | 'nw' | 'se' | 'sw';
type Shape = 'square' | 'padded';

interface EnhanceModel {
  id: string;
  label: string;
  tier?: string;
  type?: string;
}

interface Props {
  isOpen: boolean;
  onClose: () => void;
  datasetName: string;
  images: CropImage[];
  onApplied?: () => void;
}

// The cropped-output resolution presets (final pixel size of each crop).
const SIZE_PRESETS = [512, 768, 1024, 2048];
const PAD_MIN = 0;
const PAD_MAX = 1024;
const MIN_SIZE = 16;

const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));

function centeredSquare(w: number, h: number): Rect {
  const side = Math.min(w, h);
  return { x: Math.round((w - side) / 2), y: Math.round((h - side) / 2), w: side, h: side };
}

function clampRect(r: Rect, natW: number, natH: number): Rect {
  const w = clamp(r.w, MIN_SIZE, natW);
  const h = clamp(r.h, MIN_SIZE, natH);
  const x = clamp(r.x, 0, natW - w);
  const y = clamp(r.y, 0, natH - h);
  return { x, y, w, h };
}

// Shrink a rect to a centered square (used when the Square shape is active).
function squareRect(r: Rect, natW: number, natH: number): Rect {
  const side = Math.min(r.w, r.h, natW, natH);
  const cx = r.x + r.w / 2;
  const cy = r.y + r.h / 2;
  const x = clamp(cx - side / 2, 0, natW - side);
  const y = clamp(cy - side / 2, 0, natH - side);
  return { x: Math.round(x), y: Math.round(y), w: side, h: side };
}

// Expand a crop rect outward to pull in `padPx` output-pixels of extra image on
// each side, clamped to the image and aspect-preserving. This mirrors exactly
// what auto_crop.py does on export, so the editor preview is WYSIWYG.
function expandRect(r: Rect, padPx: number, outW: number, outH: number, natW: number, natH: number): Rect {
  if (padPx <= 0 || outW <= 0 || outH <= 0) return r;
  const innerW = Math.max(1, outW - 2 * padPx);
  const innerH = Math.max(1, outH - 2 * padPx);
  const dx = Math.round((padPx * r.w) / innerW);
  const dy = Math.round((padPx * r.h) / innerH);
  let nw = r.w + 2 * dx;
  let nh = r.h + 2 * dy;
  const fit = Math.min(1, natW / nw, natH / nh);
  nw = Math.max(1, Math.round(nw * fit));
  nh = Math.max(1, Math.round(nh * fit));
  const cx = r.x + r.w / 2;
  const cy = r.y + r.h / 2;
  const x = clamp(Math.round(cx - nw / 2), 0, natW - nw);
  const y = clamp(Math.round(cy - nh / 2), 0, natH - nh);
  return { x, y, w: nw, h: nh };
}

async function readSSE(res: Response, onEvent: (e: any) => void): Promise<void> {
  if (!res.body) return;
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buf = '';
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true });
    let idx: number;
    while ((idx = buf.indexOf('\n\n')) >= 0) {
      const chunk = buf.slice(0, idx);
      buf = buf.slice(idx + 2);
      for (const line of chunk.split('\n')) {
        const s = line.trim();
        if (s.startsWith('data:')) {
          try {
            onEvent(JSON.parse(s.slice(5).trim()));
          } catch {
            /* ignore non-JSON */
          }
        }
      }
    }
  }
}

// Right-angle corner brackets (classic crop-corner look). In Square mode these
// keep the box 1:1; in Padded mode they resize freely.
const CORNERS: { id: DragMode; style: React.CSSProperties; border: string; cursor: string }[] = [
  { id: 'nw', style: { left: -2, top: -2 }, border: 'border-t-[3px] border-l-[3px]', cursor: 'nwse-resize' },
  { id: 'ne', style: { right: -2, top: -2 }, border: 'border-t-[3px] border-r-[3px]', cursor: 'nesw-resize' },
  { id: 'sw', style: { left: -2, bottom: -2 }, border: 'border-b-[3px] border-l-[3px]', cursor: 'nesw-resize' },
  { id: 'se', style: { right: -2, bottom: -2 }, border: 'border-b-[3px] border-r-[3px]', cursor: 'nwse-resize' },
];
// Edge dots — only shown in Padded (free-aspect) mode.
const EDGES: { id: DragMode; style: React.CSSProperties; cursor: string }[] = [
  { id: 'n', style: { left: '50%', top: -5, transform: 'translateX(-50%)' }, cursor: 'ns-resize' },
  { id: 's', style: { left: '50%', bottom: -5, transform: 'translateX(-50%)' }, cursor: 'ns-resize' },
  { id: 'w', style: { top: '50%', left: -5, transform: 'translateY(-50%)' }, cursor: 'ew-resize' },
  { id: 'e', style: { top: '50%', right: -5, transform: 'translateY(-50%)' }, cursor: 'ew-resize' },
];

// --- single thumbnail with an adjustable dashed crop box ----------------------

function CropThumb({
  src,
  natW,
  natH,
  rect,
  padRect,
  lockSquare,
  showEdges,
  outLabel,
  onChange,
  onReset,
  onManualResize,
  disabled,
}: {
  src: string;
  natW: number;
  natH: number;
  rect: Rect;
  padRect: Rect;
  lockSquare: boolean;
  showEdges: boolean;
  outLabel: string;
  onChange: (r: Rect) => void;
  onReset: () => void;
  onManualResize: () => void;
  disabled: boolean;
}) {
  const wrapRef = useRef<HTMLDivElement>(null);
  const [dispW, setDispW] = useState(0);

  useEffect(() => {
    const el = wrapRef.current;
    if (!el) return;
    const update = () => setDispW(el.clientWidth);
    update();
    const ro = new ResizeObserver(update);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const scale = dispW > 0 ? dispW / natW : 0;
  const dispH = natH * scale;

  const stateRef = useRef({ rect, scale, natW, natH, lockSquare, onChange });
  stateRef.current = { rect, scale, natW, natH, lockSquare, onChange };
  const dragRef = useRef<{ mode: DragMode; startX: number; startY: number; rect: Rect } | null>(null);

  useEffect(() => {
    const move = (e: PointerEvent) => {
      const d = dragRef.current;
      if (!d) return;
      const st = stateRef.current;
      if (st.scale <= 0) return;
      const dx = (e.clientX - d.startX) / st.scale;
      const dy = (e.clientY - d.startY) / st.scale;

      let { x, y, w, h } = d.rect;

      if (d.mode === 'move') {
        x = clamp(d.rect.x + dx, 0, st.natW - w);
        y = clamp(d.rect.y + dy, 0, st.natH - h);
      } else {
        let x2 = d.rect.x + d.rect.w;
        let y2 = d.rect.y + d.rect.h;
        if (d.mode.includes('w')) x = clamp(d.rect.x + dx, 0, x2 - MIN_SIZE);
        if (d.mode.includes('e')) x2 = clamp(d.rect.x + d.rect.w + dx, x + MIN_SIZE, st.natW);
        if (d.mode.includes('n')) y = clamp(d.rect.y + dy, 0, y2 - MIN_SIZE);
        if (d.mode.includes('s')) y2 = clamp(d.rect.y + d.rect.h + dy, y + MIN_SIZE, st.natH);

        if (st.lockSquare) {
          // Keep the opposite corner anchored and force a 1:1 box.
          const maxW = d.mode.includes('w') ? x2 : st.natW - x;
          const maxH = d.mode.includes('n') ? y2 : st.natH - y;
          const side = clamp(Math.max(x2 - x, y2 - y), MIN_SIZE, Math.min(maxW, maxH));
          if (d.mode.includes('w')) x = x2 - side;
          else x2 = x + side;
          if (d.mode.includes('n')) y = y2 - side;
          else y2 = y + side;
        }
        w = x2 - x;
        h = y2 - y;
      }

      st.onChange({ x: Math.round(x), y: Math.round(y), w: Math.round(w), h: Math.round(h) });
    };
    const up = () => {
      dragRef.current = null;
    };
    window.addEventListener('pointermove', move);
    window.addEventListener('pointerup', up);
    return () => {
      window.removeEventListener('pointermove', move);
      window.removeEventListener('pointerup', up);
    };
  }, []);

  const startDrag = (e: React.PointerEvent, mode: DragMode) => {
    if (disabled) return;
    e.preventDefault();
    e.stopPropagation();
    // Dragging an edge handle is a deliberate free-aspect resize — unlock the
    // box from its square default for this image.
    if (mode === 'n' || mode === 's' || mode === 'e' || mode === 'w') onManualResize();
    dragRef.current = { mode, startX: e.clientX, startY: e.clientY, rect: { ...rect } };
  };

  // When padding expands the export region, the darkened area and outer outline
  // follow padRect (what's actually saved); the draggable box stays at rect.
  const hasPad =
    padRect.x !== rect.x || padRect.y !== rect.y || padRect.w !== rect.w || padRect.h !== rect.h;

  return (
    <div className="flex flex-col gap-1">
      <div
        ref={wrapRef}
        className="relative w-full select-none overflow-hidden rounded bg-black/40"
        style={{ height: dispH || undefined, aspectRatio: dispH ? undefined : `${natW} / ${natH}` }}
      >
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img
          src={src}
          alt=""
          draggable={false}
          className="pointer-events-none absolute inset-0 h-full w-full object-cover"
        />
        {scale > 0 && (
          <>
            {/* dim mask outside the exported region (follows padRect) */}
            <div className="pointer-events-none absolute inset-0">
              <div className="absolute left-0 right-0 top-0 bg-black/50" style={{ height: padRect.y * scale }} />
              <div
                className="absolute left-0 right-0 bottom-0 bg-black/50"
                style={{ top: (padRect.y + padRect.h) * scale }}
              />
              <div
                className="absolute left-0 bg-black/50"
                style={{ top: padRect.y * scale, height: padRect.h * scale, width: padRect.x * scale }}
              />
              <div
                className="absolute right-0 bg-black/50"
                style={{ top: padRect.y * scale, height: padRect.h * scale, left: (padRect.x + padRect.w) * scale }}
              />
            </div>
            {/* exported region outline (crop + pad); solid amber when padding adds context */}
            {hasPad && (
              <div
                className="pointer-events-none absolute border border-amber-400/80"
                style={{
                  left: padRect.x * scale,
                  top: padRect.y * scale,
                  width: padRect.w * scale,
                  height: padRect.h * scale,
                }}
              >
                <div className="absolute right-0.5 bottom-0.5 rounded bg-black/70 px-1 py-0.5 text-[9px] font-medium tabular-nums text-amber-300">
                  export {Math.round(padRect.w)}×{Math.round(padRect.h)}
                </div>
              </div>
            )}
            <div
              className="absolute border-2 border-dashed border-cyan-400"
              style={{
                left: rect.x * scale,
                top: rect.y * scale,
                width: rect.w * scale,
                height: rect.h * scale,
                cursor: disabled ? 'default' : 'move',
              }}
              onPointerDown={e => startDrag(e, 'move')}
            >
              <div className="absolute left-1 top-1 rounded bg-black/70 px-1.5 py-0.5 text-[10px] font-medium tabular-nums">
                <span className="text-cyan-300">{outLabel}</span>
                <span className="text-gray-500"> · {Math.round(rect.w)}×{Math.round(rect.h)} src</span>
              </div>
              {!disabled && (
                <>
                  {/* right-angle corner brackets */}
                  {CORNERS.map(c => (
                    <div
                      key={c.id}
                      onPointerDown={e => startDrag(e, c.id)}
                      className={`absolute h-4 w-4 border-cyan-300 ${c.border}`}
                      style={{ ...c.style, cursor: c.cursor }}
                    />
                  ))}
                  {/* edge dots — drag one to break the square default (padded) */}
                  {showEdges &&
                    EDGES.map(hd => (
                      <div
                        key={hd.id}
                        onPointerDown={e => startDrag(e, hd.id)}
                        className="absolute h-2.5 w-2.5 rounded-sm border border-white bg-cyan-500"
                        style={{ ...hd.style, cursor: hd.cursor }}
                      />
                    ))}
                </>
              )}
            </div>
          </>
        )}
      </div>
      <div className="flex items-center justify-between text-[10px] text-gray-500">
        <span className="truncate">{src.split(/[/\\]/).pop()?.split('?')[0]}</span>
        <button
          type="button"
          onClick={onReset}
          disabled={disabled}
          className="flex shrink-0 items-center gap-0.5 rounded px-1 py-0.5 hover:bg-gray-800 hover:text-gray-300 disabled:opacity-50"
          title="Re-center the box"
        >
          <LuRotateCcw className="h-3 w-3" />
          Reset
        </button>
      </div>
    </div>
  );
}

// --- modal --------------------------------------------------------------------

export const CropEditorModal: React.FC<Props> = ({ isOpen, onClose, datasetName, images, onApplied }) => {
  const [rects, setRects] = useState<Record<string, Rect>>({});
  const [shape, setShape] = useState<Shape>('square');
  const [padPx, setPadPx] = useState(0);
  // Per-image flag: true once the user has dragged an edge handle to break the
  // box out of its square default (padded shape only).
  const [resized, setResized] = useState<Record<string, boolean>>({});
  const [outputSize, setOutputSize] = useState(1024);
  const [target, setTarget] = useState<'face' | 'upper_body' | 'torso' | 'person'>('face');
  const [outputMode, setOutputMode] = useState<'sidecar' | 'replace'>('sidecar');
  const [enhanceModel, setEnhanceModel] = useState('none');
  const [enhanceCatalog, setEnhanceCatalog] = useState<EnhanceModel[]>([]);
  const [phase, setPhase] = useState<'idle' | 'previewing' | 'cropping' | 'enhancing'>('idle');
  const [status, setStatus] = useState('');
  const [progress, setProgress] = useState<{ current: number; total: number } | null>(null);

  const busy = phase !== 'idle';
  const lockSquare = shape === 'square';

  const markResized = useCallback((path: string) => {
    setResized(prev => (prev[path] ? prev : { ...prev, [path]: true }));
  }, []);

  const dimsByPath = useMemo(() => {
    const m: Record<string, CropImage> = {};
    for (const im of images) m[im.path] = im;
    return m;
  }, [images]);

  // Load the enhance catalog once (shared with the Enhance tool).
  useEffect(() => {
    if (!isOpen || enhanceCatalog.length > 0) return;
    fetch('/api/datasets/enhance')
      .then(r => r.json())
      .then(d => Array.isArray(d?.models) && setEnhanceCatalog(d.models))
      .catch(() => {});
  }, [isOpen, enhanceCatalog.length]);

  // Seed a centered box for any image we haven't placed yet.
  useEffect(() => {
    if (!isOpen) return;
    setRects(prev => {
      const next: Record<string, Rect> = {};
      for (const im of images) {
        next[im.path] = prev[im.path] ?? centeredSquare(im.width, im.height);
      }
      return next;
    });
  }, [isOpen, images]);

  // When Square is active, coerce every box to a centered square and forget any
  // manual free-aspect resizes (the square shape discards aspect anyway).
  useEffect(() => {
    if (shape !== 'square') return;
    setResized({});
    setRects(prev => {
      const next = { ...prev };
      for (const im of images) {
        const r = prev[im.path];
        if (r) next[im.path] = squareRect(r, im.width, im.height);
      }
      return next;
    });
  }, [shape, images]);

  const setRect = useCallback((path: string, r: Rect) => {
    setRects(prev => ({ ...prev, [path]: r }));
  }, []);

  const resetOne = useCallback(
    (path: string) => {
      const im = dimsByPath[path];
      if (im) {
        setRect(path, centeredSquare(im.width, im.height));
        setResized(prev => {
          if (!prev[path]) return prev;
          const next = { ...prev };
          delete next[path];
          return next;
        });
      }
    },
    [dimsByPath, setRect],
  );

  const runPreview = async () => {
    if (busy) return;
    setPhase('previewing');
    setStatus('Detecting…');
    // A fresh detection reframes every box, so reset to the square default.
    setResized({});
    try {
      const res = await fetch('/api/datasets/autoCrop', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          datasetName,
          images: images.map(i => i.path),
          target,
          padding: 0.2,
          preview: true,
        }),
      });
      await readSSE(res, evt => {
        if (evt.type === 'rect') {
          const dims = dimsByPath[evt.image];
          let r = clampRect({ x: evt.x, y: evt.y, w: evt.w, h: evt.h }, evt.imgW, evt.imgH);
          // Default to a square box in both shapes; only a manual edge-drag frees it.
          if (dims) r = squareRect(r, dims.width, dims.height);
          setRects(prev => ({ ...prev, [evt.image]: r }));
        } else if (evt.type === 'model_download_start' || evt.type === 'model_download') {
          setStatus('Downloading detection model (one-time)…');
        } else if (evt.type === 'model_loading') {
          setStatus('Loading detection model…');
        } else if (evt.type === 'progress') {
          setStatus(`Detecting ${evt.current}/${evt.total}…`);
        } else if (evt.type === 'error') {
          setStatus(`Error: ${evt.message}`);
        }
      });
    } catch (e) {
      setStatus(`Error: ${e instanceof Error ? e.message : 'preview failed'}`);
    } finally {
      setPhase('idle');
      setStatus(s => (s.startsWith('Error') ? s : ''));
    }
  };

  const runApply = async () => {
    if (busy) return;
    setPhase('cropping');
    setProgress({ current: 0, total: images.length });
    setStatus('');
    const newPaths: string[] = [];
    try {
      const payloadRects = images.map(i => ({
        image: i.path,
        ...rects[i.path],
        outW: outputSize,
        outH: outputSize,
        pad: padPx > 0,
        padColor: 'black',
        padPx,
      }));
      const res = await fetch('/api/datasets/autoCrop', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ datasetName, rects: payloadRects, outputMode }),
      });
      let hadError = false;
      await readSSE(res, evt => {
        if (evt.type === 'progress') setProgress({ current: evt.current, total: evt.total });
        else if (evt.type === 'result' && evt.newPath) newPaths.push(evt.newPath);
        else if (evt.type === 'error') {
          hadError = true;
          setStatus(`Error: ${evt.message}`);
        }
      });

      // Optionally enhance the cropped files in place.
      if (!hadError && enhanceModel !== 'none' && newPaths.length > 0) {
        setPhase('enhancing');
        setProgress({ current: 0, total: newPaths.length });
        const enhRes = await fetch('/api/datasets/enhance', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            datasetName,
            images: newPaths,
            model: enhanceModel,
            device: 'auto',
            maxSide: 4096,
            outputMode: 'replace',
          }),
        });
        await readSSE(enhRes, evt => {
          if (evt.type === 'progress') setProgress({ current: evt.current, total: evt.total });
          else if (evt.type === 'model_download' || evt.type === 'model_download_start')
            setStatus('Downloading enhancement model (one-time)…');
          else if (evt.type === 'error') {
            hadError = true;
            setStatus(`Crops saved, but enhance failed: ${evt.message}`);
          }
        });
      }

      if (!hadError) {
        onApplied?.();
        onClose();
      }
    } catch (e) {
      setStatus(`Error: ${e instanceof Error ? e.message : 'apply failed'}`);
    } finally {
      setPhase('idle');
      setProgress(null);
    }
  };

  const footerHint =
    phase === 'cropping' && progress
      ? `Cropping ${progress.current}/${progress.total}…`
      : phase === 'enhancing' && progress
        ? `Enhancing ${progress.current}/${progress.total}…`
        : `Drag to move · drag ${lockSquare ? 'corners' : 'handles'} to resize · output ${outputSize}²${
            padPx > 0 ? ` · +${padPx}px context` : ''
          }`;

  return (
    <Modal isOpen={isOpen} onClose={busy ? () => {} : onClose} title="Crop images" size="xl">
      <div className="flex flex-col gap-3 text-sm text-gray-200">
        {/* Controls */}
        <div className="flex flex-wrap items-center gap-2 rounded-md border border-gray-700 bg-gray-950/40 p-2">
          <div className="flex items-center gap-1.5">
            <select
              className="rounded-md border border-gray-700 bg-gray-950 px-2 py-1.5 text-xs"
              value={target}
              onChange={e => setTarget(e.target.value as typeof target)}
              disabled={busy}
              title="What the preview detects to place each box"
            >
              <option value="face">Face</option>
              <option value="upper_body">Upper body</option>
              <option value="torso">Torso</option>
              <option value="person">Person</option>
            </select>
            <button
              type="button"
              onClick={runPreview}
              disabled={busy}
              className="flex items-center gap-1.5 rounded-md bg-cyan-700 px-3 py-1.5 text-xs font-medium text-white hover:bg-cyan-600 disabled:cursor-not-allowed disabled:opacity-60"
            >
              {phase === 'previewing' ? (
                <LuLoader className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <LuScan className="h-3.5 w-3.5" />
              )}
              Preview
            </button>
          </div>

          <span className="mx-1 h-5 w-px bg-gray-700" />

          {/* Shape */}
          <div className="flex items-center gap-1 text-xs text-gray-400">
            <span>Shape</span>
            <div className="flex overflow-hidden rounded-md border border-gray-600">
              {(['square', 'padded'] as Shape[]).map(s => (
                <button
                  key={s}
                  type="button"
                  onClick={() => setShape(s)}
                  disabled={busy}
                  className={`px-2 py-1.5 capitalize disabled:opacity-60 ${
                    shape === s ? 'bg-cyan-700 text-white' : 'text-gray-300 hover:bg-gray-800'
                  }`}
                >
                  {s}
                </button>
              ))}
            </div>
          </div>

          {/* Pad amount — expands the crop outward to include more of the image */}
          <label
            className="flex items-center gap-1.5 text-xs text-gray-400"
            title="Extra image context pulled in around the crop, in output pixels (0 = tight crop)"
          >
            Pad
              <input
                type="range"
                min={PAD_MIN}
                max={PAD_MAX}
                step={1}
                value={padPx}
                onChange={e => setPadPx(clamp(parseInt(e.target.value, 10) || 0, PAD_MIN, PAD_MAX))}
                disabled={busy}
                className="h-1.5 w-28 cursor-pointer accent-cyan-500 disabled:opacity-60"
              />
              <input
                type="number"
                min={PAD_MIN}
                max={PAD_MAX}
                step={1}
                value={padPx}
                onChange={e => setPadPx(clamp(parseInt(e.target.value, 10) || 0, PAD_MIN, PAD_MAX))}
                disabled={busy}
                className="w-16 rounded-md border border-gray-700 bg-gray-950 px-2 py-1.5 text-xs tabular-nums"
              />
              <span className="text-gray-500">px</span>
            </label>

          {/* Output size (cropped dimensions) */}
          <div className="flex items-center gap-1 text-xs text-gray-400">
            <span>Size</span>
            {SIZE_PRESETS.map(p => (
              <button
                key={p}
                type="button"
                onClick={() => setOutputSize(p)}
                disabled={busy}
                className={`rounded-md border px-2 py-1.5 disabled:opacity-60 ${
                  outputSize === p
                    ? 'border-cyan-500 bg-cyan-900/30 text-cyan-100'
                    : 'border-gray-600 text-gray-300 hover:bg-gray-800'
                }`}
              >
                {p}
              </button>
            ))}
            <input
              type="number"
              min={16}
              max={8192}
              step={64}
              value={outputSize}
              onChange={e => setOutputSize(clamp(parseInt(e.target.value, 10) || 0, 16, 8192))}
              disabled={busy}
              className="w-20 rounded-md border border-gray-700 bg-gray-950 px-2 py-1.5"
              title="Custom cropped output size (px)"
            />
            <span className="text-gray-500">px²</span>
          </div>

          <span className="ml-auto" />

          {/* Enhance */}
          <label className="flex items-center gap-1 text-xs text-gray-400">
            <LuSparkles className="h-3.5 w-3.5 text-cyan-300" />
            Enhance
            <select
              className="rounded-md border border-gray-700 bg-gray-950 px-2 py-1.5 text-xs"
              value={enhanceModel}
              onChange={e => setEnhanceModel(e.target.value)}
              disabled={busy}
              title="Optionally run an enhancer on each cropped image"
            >
              <option value="none">None</option>
              {enhanceCatalog.map(m => (
                <option key={m.id} value={m.id}>
                  {m.label}
                </option>
              ))}
            </select>
          </label>

          <label className="flex items-center gap-1 text-xs text-gray-400">
            Output
            <select
              className="rounded-md border border-gray-700 bg-gray-950 px-2 py-1.5 text-xs"
              value={outputMode}
              onChange={e => setOutputMode(e.target.value as 'sidecar' | 'replace')}
              disabled={busy}
            >
              <option value="sidecar">New .crop files</option>
              <option value="replace">Replace originals</option>
            </select>
          </label>
        </div>

        {status && (
          <div className={`text-xs ${status.startsWith('Error') ? 'text-red-400' : 'text-gray-400'}`}>{status}</div>
        )}

        {/* Thumbnail grid */}
        <div className="grid max-h-[56vh] grid-cols-2 gap-3 overflow-y-auto pr-1 md:grid-cols-3">
          {images.map(im => {
            const r = rects[im.path];
            if (!r) return null;
            return (
              <CropThumb
                key={im.path}
                src={`/api/img/${encodeURIComponent(im.path)}`}
                natW={im.width}
                natH={im.height}
                rect={r}
                padRect={expandRect(r, padPx, outputSize, outputSize, im.width, im.height)}
                lockSquare={shape === 'square' || !resized[im.path]}
                showEdges={shape === 'padded'}
                outLabel={`${outputSize}²`}
                disabled={busy}
                onChange={nr => setRect(im.path, nr)}
                onReset={() => resetOne(im.path)}
                onManualResize={() => markResized(im.path)}
              />
            );
          })}
        </div>

        {/* Footer */}
        <div className="mt-1 flex items-center justify-between gap-2">
          <div className="text-xs text-gray-500">{footerHint}</div>
          <div className="flex gap-2">
            <button
              type="button"
              className="rounded-md border border-gray-600 px-3 py-1.5 text-sm text-gray-200 hover:bg-gray-800 disabled:opacity-60"
              onClick={onClose}
              disabled={busy}
            >
              Cancel
            </button>
            <button
              type="button"
              onClick={runApply}
              disabled={busy || images.length === 0}
              className="flex items-center gap-1.5 rounded-md bg-cyan-700 px-3 py-1.5 text-sm font-medium text-white hover:bg-cyan-600 disabled:cursor-not-allowed disabled:opacity-60"
            >
              {phase === 'cropping' || phase === 'enhancing' ? (
                <LuLoader className="h-4 w-4 animate-spin" />
              ) : (
                <LuCrop className="h-4 w-4" />
              )}
              Apply to {images.length}
            </button>
          </div>
        </div>
      </div>
    </Modal>
  );
};

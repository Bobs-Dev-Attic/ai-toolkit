import { NextResponse } from 'next/server';
import fs from 'fs';
import os from 'os';
import path from 'path';
import {
  filterImagesWithinFolder,
  isSubPath,
  resolveDatasetFolder,
  spawnImageOpStream,
} from '@/server/imageOps';
import { applyHfCacheEnv } from '@/server/hfCache';

export const runtime = 'nodejs';
export const dynamic = 'force-dynamic';

const ALLOWED_TARGETS = new Set(['face', 'upper_body', 'torso', 'person']);
const ALLOWED_TORSO_TIGHTNESS = new Set(['tight', 'medium', 'wide']);

export async function POST(request: Request) {
  await applyHfCacheEnv();
  let body: any;
  try {
    body = await request.json();
  } catch {
    return NextResponse.json({ error: 'Invalid request body' }, { status: 400 });
  }

  const {
    datasetName,
    images,
    target = 'face',
    padding = 0.2,
    outputSizeMode = 'none', // 'none' | 'square' | 'exact'
    squareSize = 512,
    exactWidth = 512,
    exactHeight = 512,
    fit = 'cover',
    padColor = 'black',
    outputMode = 'sidecar',
    minConfidence = 0.4,
    torsoTightness = 'medium',
    preview = false,
    rects, // explicit crop rects from the interactive editor
  } = body;

  if (!datasetName || typeof datasetName !== 'string') {
    return NextResponse.json({ error: 'Dataset name is required' }, { status: 400 });
  }

  let datasetFolder: string;
  try {
    datasetFolder = await resolveDatasetFolder(datasetName);
  } catch (error) {
    return NextResponse.json(
      { error: error instanceof Error ? error.message : 'Invalid dataset' },
      { status: 400 },
    );
  }

  const outMode = outputMode === 'replace' ? 'replace' : 'sidecar';

  // --- Preview mode: detect and stream a suggested rect per image, write nothing.
  if (preview === true) {
    const previewImages = filterImagesWithinFolder(images, datasetFolder);
    if (previewImages.length === 0) {
      return NextResponse.json({ error: 'No valid images in selection' }, { status: 400 });
    }
    const previewArgs = [
      '--target',
      ALLOWED_TARGETS.has(target) ? target : 'face',
      '--padding',
      String(Math.max(0, Math.min(2, Number(padding) || 0))),
      '--min-confidence',
      String(Math.max(0, Math.min(1, Number(minConfidence) || 0.4))),
      '--torso-tightness',
      ALLOWED_TORSO_TIGHTNESS.has(torsoTightness) ? torsoTightness : 'medium',
      '--preview',
    ];
    return spawnImageOpStream({
      request,
      script: 'auto_crop.py',
      images: previewImages,
      extraArgs: previewArgs,
    });
  }

  // --- Explicit-rect mode: crop each image to the exact rectangle from the editor.
  if (Array.isArray(rects)) {
    interface CleanRect {
      image: string;
      x: number;
      y: number;
      w: number;
      h: number;
      outW?: number;
      outH?: number;
      pad?: boolean;
      padColor?: string;
      padPx?: number;
    }
    const cleanRects: CleanRect[] = [];
    for (const r of rects) {
      if (!r || typeof r.image !== 'string') continue;
      const abs = path.resolve(r.image);
      if (!isSubPath(datasetFolder, abs) || !fs.existsSync(abs)) continue;
      const x = Math.max(0, Math.floor(Number(r.x) || 0));
      const y = Math.max(0, Math.floor(Number(r.y) || 0));
      const w = Math.floor(Number(r.w) || 0);
      const h = Math.floor(Number(r.h) || 0);
      if (w < 1 || h < 1) continue;
      const entry: CleanRect = { image: r.image, x, y, w, h };
      const outW = Math.floor(Number(r.outW) || 0);
      const outH = Math.floor(Number(r.outH) || 0);
      if (outW > 0 && outH > 0) {
        entry.outW = Math.min(8192, outW);
        entry.outH = Math.min(8192, outH);
      }
      if (r.pad) {
        entry.pad = true;
        entry.padColor = typeof r.padColor === 'string' ? r.padColor : 'black';
        entry.padPx = Math.max(0, Math.min(2048, Math.floor(Number(r.padPx) || 0)));
      }
      cleanRects.push(entry);
    }
    if (cleanRects.length === 0) {
      return NextResponse.json({ error: 'No valid crop rects' }, { status: 400 });
    }

    const rectsFile = path.join(
      os.tmpdir(),
      `aitk-crop-rects-${Date.now()}-${Math.round(Math.random() * 1e9)}.json`,
    );
    fs.writeFileSync(rectsFile, JSON.stringify(cleanRects), 'utf-8');

    return spawnImageOpStream({
      request,
      script: 'auto_crop.py',
      images: cleanRects.map(r => r.image),
      extraArgs: ['--rects', rectsFile, '--output-mode', outMode],
      cleanupPaths: [rectsFile],
    });
  }

  const validImages = filterImagesWithinFolder(images, datasetFolder);
  if (validImages.length === 0) {
    return NextResponse.json({ error: 'No valid images in selection' }, { status: 400 });
  }

  let outputSizeArg = 'none';
  if (outputSizeMode === 'square') {
    const n = Math.max(16, Math.min(4096, Number(squareSize) || 512));
    outputSizeArg = `square:${n}`;
  } else if (outputSizeMode === 'exact') {
    const w = Math.max(16, Math.min(8192, Number(exactWidth) || 512));
    const h = Math.max(16, Math.min(8192, Number(exactHeight) || 512));
    outputSizeArg = `exact:${w}x${h}`;
  }

  const extraArgs = [
    '--target',
    ALLOWED_TARGETS.has(target) ? target : 'face',
    '--padding',
    String(Math.max(0, Math.min(2, Number(padding) || 0))),
    '--output-size',
    outputSizeArg,
    '--fit',
    ['fit', 'cover', 'pad', 'stretch'].includes(fit) ? fit : 'cover',
    '--pad-color',
    String(padColor || 'black'),
    '--output-mode',
    outputMode === 'replace' ? 'replace' : 'sidecar',
    '--min-confidence',
    String(Math.max(0, Math.min(1, Number(minConfidence) || 0.4))),
    '--torso-tightness',
    ALLOWED_TORSO_TIGHTNESS.has(torsoTightness) ? torsoTightness : 'medium',
  ];

  return spawnImageOpStream({
    request,
    script: 'auto_crop.py',
    images: validImages,
    extraArgs,
  });
}

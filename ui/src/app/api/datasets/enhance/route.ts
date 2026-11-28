import { NextResponse } from 'next/server';
import { spawn } from 'child_process';
import path from 'path';
import {
  filterImagesWithinFolder,
  resolveDatasetFolder,
  spawnImageOpStream,
  getPythonExecutable,
} from '@/server/imageOps';
import { applyHfCacheEnv } from '@/server/hfCache';
import { TOOLKIT_ROOT } from '@/paths';

export const runtime = 'nodejs';
export const dynamic = 'force-dynamic';

const ALLOWED_MODELS = new Set([
  'realesrgan_x4plus', 'realesrgan_x2', 'ultrasharp_x4', 'nmkd_siax_x4',
  'gfpgan_1_4', 'codeformer', 'seedvr2_3b', 'supir',
]);

// GET -> the model catalog (ids, labels, tiers, scale, time-estimate coeffs),
// read straight from the Python script so there is one source of truth.
export async function GET() {
  return await new Promise<Response>(resolve => {
    const child = spawn(getPythonExecutable(), [
      path.join(TOOLKIT_ROOT, 'scripts', 'enhance_images.py'), '--list-models',
    ], { cwd: TOOLKIT_ROOT, env: { ...process.env, PYTHONIOENCODING: 'utf-8' }, windowsHide: true });

    let out = '';
    child.stdout.on('data', d => (out += d.toString()));
    child.on('error', err => resolve(NextResponse.json({ error: err.message }, { status: 500 })));
    child.on('close', () => {
      // The catalog arrives as one {"type":"catalog","models":[...]} line.
      for (const line of out.split('\n')) {
        const s = line.trim();
        if (!s) continue;
        try {
          const parsed = JSON.parse(s);
          if (parsed?.type === 'catalog') {
            resolve(NextResponse.json({ models: parsed.models }));
            return;
          }
        } catch {
          /* skip noise */
        }
      }
      resolve(NextResponse.json({ error: 'Could not read enhancer catalog' }, { status: 500 }));
    });
  });
}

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
    model,
    device = 'auto',
    maxSide = 2048,
    outputMode = 'sidecar',
  } = body;

  if (!datasetName || typeof datasetName !== 'string') {
    return NextResponse.json({ error: 'Dataset name is required' }, { status: 400 });
  }
  if (!ALLOWED_MODELS.has(model)) {
    return NextResponse.json({ error: 'Unknown model' }, { status: 400 });
  }
  const dev = device === 'cpu' || device === 'cuda' ? device : 'auto';
  const outMode = outputMode === 'replace' ? 'replace' : 'sidecar';

  let datasetFolder: string;
  try {
    datasetFolder = await resolveDatasetFolder(datasetName);
  } catch (error) {
    return NextResponse.json(
      { error: error instanceof Error ? error.message : 'Invalid dataset' },
      { status: 400 },
    );
  }

  const validImages = filterImagesWithinFolder(images, datasetFolder);
  if (validImages.length === 0) {
    return NextResponse.json({ error: 'No valid images in selection' }, { status: 400 });
  }

  const extraArgs = [
    '--model', String(model),
    '--device', String(dev),
    '--max-side', String(Number.isFinite(Number(maxSide)) ? Math.max(0, Math.floor(Number(maxSide))) : 2048),
    '--output-mode', outMode,
  ];

  // No datasetFolder passed → spawner does not add --dataset-dir (the enhance
  // script takes only --image-list). Images were already validated above.
  return spawnImageOpStream({
    request,
    script: 'enhance_images.py',
    images: validImages,
    extraArgs,
  });
}

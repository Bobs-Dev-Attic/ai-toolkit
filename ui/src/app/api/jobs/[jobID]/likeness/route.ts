import { NextRequest, NextResponse } from 'next/server';
import prisma from '@/server/prisma';
import path from 'path';
import fs from 'fs';
import { spawn } from 'child_process';
import { getTrainingFolder } from '@/server/settings';
import { getPythonExecutable } from '@/server/imageOps';
import { applyHfCacheEnv } from '@/server/hfCache';
import { TOOLKIT_ROOT } from '@/paths';

export const runtime = 'nodejs';
export const dynamic = 'force-dynamic';

// Measures how much a run's generated samples resemble its training dataset,
// retroactively, from images already on disk. Runs a CPU-by-default Python
// helper so it never competes with an in-progress training job for VRAM.
//
//   GET  -> the last cached result (likeness.json in the job folder), or 404
//   POST -> run the comparison, stream NDJSON progress as SSE, cache the result

function datasetFoldersFromConfig(jobConfigJson: string): string[] {
  try {
    const parsed = JSON.parse(jobConfigJson);
    const datasets = parsed?.config?.process?.[0]?.datasets ?? [];
    const folders: string[] = [];
    for (const d of datasets) {
      // Skip regularization sets — they are not the subject we want to match.
      if (d?.is_reg) continue;
      const fp = d?.folder_path;
      if (typeof fp === 'string' && fp.trim()) folders.push(fp);
    }
    return Array.from(new Set(folders));
  } catch {
    return [];
  }
}

async function resolveJobPaths(jobID: string) {
  const job = await prisma.job.findUnique({ where: { id: jobID } });
  if (!job) return null;
  const trainingFolder = await getTrainingFolder();
  const jobFolder = path.join(trainingFolder, job.name);
  return {
    job,
    jobFolder,
    samplesFolder: path.join(jobFolder, 'samples'),
    cachePath: path.join(jobFolder, 'likeness.json'),
  };
}

export async function GET(_request: NextRequest, { params }: { params: { jobID: string } }) {
  const { jobID } = await params;
  const resolved = await resolveJobPaths(jobID);
  if (!resolved) return NextResponse.json({ error: 'Job not found' }, { status: 404 });

  try {
    const raw = await fs.promises.readFile(resolved.cachePath, 'utf-8');
    return NextResponse.json({ result: JSON.parse(raw) });
  } catch {
    return NextResponse.json({ result: null });
  }
}

export async function POST(request: NextRequest, { params }: { params: { jobID: string } }) {
  const { jobID } = await params;
  await applyHfCacheEnv();

  const resolved = await resolveJobPaths(jobID);
  if (!resolved) {
    return NextResponse.json({ error: 'Job not found' }, { status: 404 });
  }
  const { job, samplesFolder, cachePath } = resolved;

  if (!fs.existsSync(samplesFolder)) {
    return NextResponse.json({ error: 'No samples have been generated for this run yet.' }, { status: 400 });
  }

  const datasetFolders = datasetFoldersFromConfig(job.job_config).filter(fp => fs.existsSync(fp));
  if (datasetFolders.length === 0) {
    return NextResponse.json({ error: 'No readable dataset folder found in this job config.' }, { status: 400 });
  }

  // Parse optional request options (device, step, no-clip). Defaults keep this
  // off the GPU so a running training job is undisturbed.
  let body: any = {};
  try {
    body = await request.json();
  } catch {
    body = {};
  }
  const device = body?.device === 'cuda' ? 'cuda' : 'cpu';

  const scriptPath = path.join(TOOLKIT_ROOT, 'scripts', 'compare_samples.py');
  const args: string[] = [
    scriptPath,
    '--samples-dir', samplesFolder,
    '--device', device,
    '--output', cachePath,
  ];
  for (const f of datasetFolders) args.push('--dataset-dir', f);
  if (typeof body?.step === 'number' && Number.isFinite(body.step)) args.push('--step', String(body.step));
  if (body?.noClip) args.push('--no-clip');

  const child = spawn(getPythonExecutable(), args, {
    cwd: TOOLKIT_ROOT,
    env: { ...process.env, PYTHONIOENCODING: 'utf-8', PYTHONUNBUFFERED: '1' },
    windowsHide: true,
  });

  const encoder = new TextEncoder();
  const stream = new ReadableStream({
    start(controller) {
      let closed = false;
      let stdoutBuffer = '';
      let stderrTail = '';
      let scriptReportedError = false;

      const send = (event: object) => {
        if (closed) return;
        controller.enqueue(encoder.encode(`data: ${JSON.stringify(event)}\n\n`));
      };
      const finish = () => {
        if (closed) return;
        closed = true;
        try {
          controller.close();
        } catch {
          /* already closed */
        }
      };

      child.stdout.on('data', (data: Buffer) => {
        stdoutBuffer += data.toString();
        let nl: number;
        while ((nl = stdoutBuffer.indexOf('\n')) >= 0) {
          const line = stdoutBuffer.slice(0, nl).trim();
          stdoutBuffer = stdoutBuffer.slice(nl + 1);
          if (!line) continue;
          try {
            const parsed = JSON.parse(line);
            if (parsed?.type === 'error') scriptReportedError = true;
            send(parsed);
          } catch {
            /* ignore non-JSON noise from model loaders */
          }
        }
      });

      child.stderr.on('data', (data: Buffer) => {
        const text = data.toString();
        stderrTail = (stderrTail + text).slice(-4000);
      });

      child.on('error', err => {
        send({ type: 'error', message: err.message });
        finish();
      });

      child.on('close', code => {
        const remaining = stdoutBuffer.trim();
        if (remaining) {
          try {
            const parsed = JSON.parse(remaining);
            if (parsed?.type === 'error') scriptReportedError = true;
            send(parsed);
          } catch {
            /* ignore */
          }
        }
        if (code !== 0 && !scriptReportedError) {
          const lines = stderrTail
            .split(/\r?\n/)
            .map(l => l.trim())
            .filter(Boolean)
            .slice(-6);
          send({ type: 'error', message: lines.length ? lines.join('\n') : `compare_samples.py exited with code ${code}` });
        }
        send({ type: 'end' });
        finish();
      });

      request.signal.addEventListener('abort', () => {
        try {
          child.kill();
        } catch {
          /* already gone */
        }
        finish();
      });
    },
  });

  return new Response(stream, {
    headers: {
      'Content-Type': 'text/event-stream; charset=utf-8',
      'Cache-Control': 'no-cache, no-transform',
      Connection: 'keep-alive',
      'X-Accel-Buffering': 'no',
    },
  });
}

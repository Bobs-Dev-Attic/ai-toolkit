import { NextResponse } from 'next/server';
import fs from 'fs';
import path from 'path';
import { imageSize } from 'image-size';
import { getDatasetsRoot } from '@/server/settings';

const STATIC_IMAGE_EXT = new Set(['.png', '.jpg', '.jpeg', '.webp']);

export async function POST(request: Request) {
  const datasetsPath = await getDatasetsRoot();
  const body = await request.json();
  const { datasetName } = body;
  if (typeof datasetName !== 'string' || datasetName.trim() === '') {
    return NextResponse.json({ error: 'Invalid dataset name' }, { status: 400 });
  }
  const datasetFolder = path.resolve(datasetsPath, datasetName);
  // Must resolve to a direct child of the datasets root; rejects "..", absolute paths, and the root itself.
  if (path.dirname(datasetFolder) !== datasetsPath || datasetFolder === datasetsPath) {
    return NextResponse.json({ error: 'Invalid dataset name' }, { status: 400 });
  }

  try {
    // Check if folder exists
    if (!fs.existsSync(datasetFolder)) {
      return NextResponse.json({ error: `Folder '${datasetName}' not found` }, { status: 404 });
    }

    // Find all images recursively
    const imageFiles = await findImagesRecursively(datasetFolder);

    // Sort server-side so the client doesn't have to sort large lists.
    imageFiles.sort((a, b) => a.localeCompare(b));

    const result = imageFiles.map(imgPath => {
      const item: { img_path: string; size?: number; width?: number; height?: number; caption?: string } = {
        img_path: imgPath,
      };
      try {
        item.size = fs.statSync(imgPath).size;
        // Reading the image header is cheap (a few KB), much faster than
        // decoding pixels. Only attempt it for still-image formats.
        if (STATIC_IMAGE_EXT.has(path.extname(imgPath).toLowerCase())) {
          const dims = imageSize(fs.readFileSync(imgPath));
          item.width = dims.width;
          item.height = dims.height;
        }
        // Sibling caption (the training prompt for this image). Datasets pair
        // each image with a same-basename .txt (caption_ext defaults to txt).
        const captionPath = imgPath.replace(/\.[^./\\]+$/, '.txt');
        if (captionPath !== imgPath && fs.existsSync(captionPath)) {
          item.caption = fs.readFileSync(captionPath, 'utf-8').trim();
        }
      } catch {
        // best-effort; leave the fields undefined
      }
      return item;
    });

    return NextResponse.json({ images: result });
  } catch (error) {
    console.error('Error finding images:', error);
    return NextResponse.json({ error: 'Failed to process request' }, { status: 500 });
  }
}

/**
 * Recursively finds all image files in a directory and its subdirectories
 * @param dir Directory to search
 * @returns Array of absolute paths to image files
 */
async function findImagesRecursively(dir: string, visited: Set<string> = new Set()): Promise<string[]> {
  // realpath guard so symlink cycles can't recurse forever
  const real = await fs.promises.realpath(dir).catch(() => dir);
  if (visited.has(real)) return [];
  visited.add(real);

  const imageExtensions = ['.png', '.jpg', '.jpeg', '.webp', '.mp4', '.avi', '.mov', '.mkv', '.wmv', '.m4v', '.flv', '.mp3', '.wav', '.flac', '.ogg'];
  let results: string[] = [];

  // withFileTypes avoids a separate stat per entry — a big win on large datasets.
  // Async readdir yields between directories so other requests aren't blocked.
  const entries = await fs.promises.readdir(dir, { withFileTypes: true });

  const subdirs: string[] = [];
  for (const entry of entries) {
    const name = entry.name;
    if (name.startsWith('.')) continue;
    const itemPath = path.join(dir, name);

    let isDir = entry.isDirectory();
    let isFile = entry.isFile();
    if (entry.isSymbolicLink()) {
      // follow symlinks; broken links are skipped
      const stat = await fs.promises.stat(itemPath).catch(() => null);
      isDir = !!stat?.isDirectory();
      isFile = !!stat?.isFile();
    }

    if (isDir) {
      if (name === '_controls') continue;
      subdirs.push(itemPath);
    } else if (isFile) {
      const ext = path.extname(name).toLowerCase();
      if (imageExtensions.includes(ext)) {
        results.push(itemPath);
      }
    }
  }

  // Recurse into subdirectories concurrently.
  const nested = await Promise.all(subdirs.map(subdir => findImagesRecursively(subdir, visited)));
  for (const list of nested) {
    results = results.concat(list);
  }

  return results;
}

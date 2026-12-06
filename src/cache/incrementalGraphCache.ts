// SPDX-License-Identifier: Apache-2.0
// Incremental StableHLO/Shardy compilation cache inspired by CocoIndex incremental dataflow.

import { createHash } from 'node:crypto';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { dirname } from 'node:path';

export interface ShardingMeshSpec {
  readonly meshName: string;
  readonly axes: readonly { readonly name: string; readonly size: number }[];
}

export interface CompilationCacheEntry {
  readonly graphKey: string;
  readonly targetBackend: 'coral-edgetpu' | 'amd-xdna2' | 'cloud-tpu' | 'cpu-fallback';
  readonly artifactHash: string;
  readonly compiledAt: string;
}

export function computeGraphKey(stableHloText: string, mesh: ShardingMeshSpec): string {
  const canonicalMesh = `${mesh.meshName}:${mesh.axes.map((a) => `${a.name}=${a.size}`).join(',')}`;
  return createHash('sha256')
    .update(`${canonicalMesh}\n---\n${stableHloText.trim()}`, 'utf8')
    .digest('hex');
}

export async function lookupOrRecordCompilation(
  indexPath: string,
  entry: CompilationCacheEntry
): Promise<{ readonly hit: boolean; readonly entry: CompilationCacheEntry }> {
  let store: Record<string, CompilationCacheEntry> = {};
  try {
    const raw = await readFile(indexPath, 'utf8');
    const parsed: unknown = JSON.parse(raw);
    if (typeof parsed === 'object' && parsed !== null) {
      store = parsed as Record<string, CompilationCacheEntry>;
    }
  } catch {
    // Cache file does not exist yet; start clean
  }

  const existing = store[entry.graphKey];
  if (existing && existing.targetBackend === entry.targetBackend) {
    return { hit: true, entry: existing };
  }

  store[entry.graphKey] = entry;
  await mkdir(dirname(indexPath), { recursive: true });
  await writeFile(indexPath, `${JSON.stringify(store, null, 2)}\n`, 'utf8');
  return { hit: false, entry };
}

import { describe, expect, test } from 'bun:test';
import { applyMmr } from '../../src/core/search/mmr.ts';
import type { SearchResult } from '../../src/core/types.ts';

function result(chunk_id: number, score: number): SearchResult {
  return {
    slug: `page-${chunk_id}`,
    page_id: chunk_id,
    title: `Page ${chunk_id}`,
    type: 'concept',
    chunk_text: `chunk ${chunk_id}`,
    chunk_source: 'compiled_truth',
    chunk_id,
    chunk_index: 0,
    score,
    stale: false,
  };
}

function chunkIds(results: SearchResult[]): number[] {
  return results.map(r => r.chunk_id);
}

describe('applyMmr', () => {
  test('lambda=1.0 leaves input order unchanged and returns the input array', () => {
    const results = [result(1, 0.9), result(2, 0.8), result(3, 0.7)];
    const embeddingMap = new Map([
      [1, new Float32Array([1, 0])],
      [2, new Float32Array([0.99, 0.01])],
      [3, new Float32Array([0, 1])],
    ]);

    const reordered = applyMmr(results, embeddingMap, 1.0);

    expect(reordered).toBe(results);
    expect(chunkIds(reordered)).toEqual([1, 2, 3]);
  });

  test('lambda=0.5 promotes an orthogonal result above a near-duplicate', () => {
    const results = [result(1, 1.0), result(2, 0.95), result(3, 0.9)];
    const embeddingMap = new Map([
      [1, new Float32Array([1, 0])],
      [2, new Float32Array([0.99, 0.01])],
      [3, new Float32Array([0, 1])],
    ]);

    const reordered = applyMmr(results, embeddingMap, 0.5);

    expect(chunkIds(reordered)).toEqual([1, 3, 2]);
    expect(reordered.map(r => r.score)).toEqual([1.0, 0.9, 0.95]);
  });

  test('first pick is highest relevance even when lambda is 0', () => {
    const results = [result(1, 0.9), result(2, 1.0), result(3, 0.8)];
    const embeddingMap = new Map([
      [1, new Float32Array([1, 0])],
      [2, new Float32Array([0.99, 0.01])],
      [3, new Float32Array([0, 1])],
    ]);

    expect(applyMmr(results, embeddingMap, 0)[0]).toBe(results[1]);
  });

  test('missing or empty embedding map leaves order unchanged', () => {
    const results = [result(1, 0.9), result(2, 0.8), result(3, 0.7)];

    expect(applyMmr(results, undefined, 0.5)).toBe(results);
    expect(applyMmr(results, new Map(), 0.5)).toBe(results);
    expect(chunkIds(applyMmr(results, undefined, 0.5))).toEqual([1, 2, 3]);
    expect(chunkIds(applyMmr(results, new Map(), 0.5))).toEqual([1, 2, 3]);
  });

  test('missing chunk_id embedding does not throw and keeps every result', () => {
    const results = [result(1, 1.0), result(2, 0.95), result(3, 0.9)];
    const embeddingMap = new Map([
      [1, new Float32Array([1, 0])],
      [3, new Float32Array([0, 1])],
    ]);

    const reordered = applyMmr(results, embeddingMap, 0.5);

    expect(new Set(chunkIds(reordered))).toEqual(new Set([1, 2, 3]));
    expect(reordered).toHaveLength(results.length);
  });

  test('all input members are present exactly once after reordering', () => {
    const results = [result(1, 1.0), result(2, 0.95), result(3, 0.9), result(4, 0.85)];
    const embeddingMap = new Map([
      [1, new Float32Array([1, 0, 0])],
      [2, new Float32Array([0.99, 0.01, 0])],
      [3, new Float32Array([0, 1, 0])],
      [4, new Float32Array([0, 0, 1])],
    ]);

    const reordered = applyMmr(results, embeddingMap, 0.4);
    const ids = chunkIds(reordered);

    expect(reordered).toHaveLength(results.length);
    expect(new Set(ids).size).toBe(results.length);
    expect(new Set(ids)).toEqual(new Set(chunkIds(results)));
    expect(reordered.every(r => results.includes(r))).toBe(true);
  });
});

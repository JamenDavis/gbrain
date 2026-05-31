import type { SearchResult } from '../types.ts';

function cosineSimilarity(a: Float32Array, b: Float32Array): number {
  let dot = 0, magA = 0, magB = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    magA += a[i] * a[i];
    magB += b[i] * b[i];
  }
  const denom = Math.sqrt(magA) * Math.sqrt(magB);
  return denom === 0 ? 0 : dot / denom;
}

/**
 * Greedy MMR re-ordering. Returns the SAME results in a diversity-balanced
 * order. No-op (returns input unchanged) when lambda >= 1.0, results.length <= 1,
 * or no embeddings are available. Scores are preserved (order changes only).
 */
export function applyMmr(
  results: SearchResult[],
  embeddingMap: Map<number, Float32Array> | undefined,
  lambda: number,
): SearchResult[] {
  if (lambda >= 1.0 || results.length <= 1 || !embeddingMap || embeddingMap.size === 0) return results;

  const maxScore = Math.max(...results.map(r => r.score));
  const relevance = (r: SearchResult): number => maxScore > 0 ? r.score / maxScore : 0;
  const remaining = [...results];
  const selected: SearchResult[] = [];

  while (remaining.length > 0) {
    let bestIndex = 0;
    let bestScore = -Infinity;

    for (let i = 0; i < remaining.length; i++) {
      const candidate = remaining[i];
      const rel = relevance(candidate);
      const candidateEmb = embeddingMap.get(candidate.chunk_id);
      let maxSim = 0;

      if (candidateEmb) {
        for (const s of selected) {
          const selectedEmb = embeddingMap.get(s.chunk_id);
          if (!selectedEmb) continue;
          maxSim = Math.max(maxSim, cosineSimilarity(candidateEmb, selectedEmb));
        }
      }

      const score = lambda * rel - (1 - lambda) * maxSim;
      const bestRel = relevance(remaining[bestIndex]);
      if (score > bestScore || (score === bestScore && rel > bestRel)) {
        bestScore = score;
        bestIndex = i;
      }
    }

    selected.push(remaining.splice(bestIndex, 1)[0]);
  }

  return selected;
}

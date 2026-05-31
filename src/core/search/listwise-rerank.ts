import { createHash } from 'crypto';
import type { SearchResult } from '../types.ts';
import { chat, type ChatOpts, type ChatResult } from '../ai/gateway.ts';
import { logRerankFailure } from '../rerank-audit.ts';

const DEFAULT_TOP_N = 20;
const DEFAULT_WINDOW_SIZE = 20;
const DEFAULT_STEP = 10;
const DEFAULT_MAX_TOKENS = 256;
const MAX_PASSAGE_CHARS = 600;

export interface ListwiseRerankOpts {
  enabled: boolean;
  /** How many top results to listwise-rerank (default 20). The tail keeps its order. */
  topN?: number;
  /** Sliding-window size (default 20) + step (default 10) - RankGPT processes back-to-front. */
  windowSize?: number;
  step?: number;
  /** "provider:modelId"; undefined => gateway uses config.chat_model. */
  model?: string;
  maxTokens?: number;
  /** Test seam - when set, used instead of gateway.chat. Production never sets this. */
  chatFn?: (opts: ChatOpts) => Promise<ChatResult>;
}

/** SHA-256 prefix (8 chars) of the query text for privacy-preserving audit. */
function hashQuery(query: string): string {
  return createHash('sha256').update(query, 'utf8').digest('hex').slice(0, 8);
}

function logFailure(query: string, opts: ListwiseRerankOpts, docCount: number, err: unknown): void {
  try {
    logRerankFailure({
      model: `listwise:${opts.model ?? 'default'}`,
      reason: 'unknown',
      query_hash: hashQuery(query),
      doc_count: docCount,
      error_summary: err instanceof Error ? err.message : String(err),
    });
  } catch {
    // Audit logging must never break search.
  }
}

function parsePermutation(text: string, length: number): number[] {
  const order: number[] = [];
  const seen = new Set<number>();
  for (const match of text.matchAll(/\[(\d+)\]/g)) {
    const index = Number.parseInt(match[1]!, 10) - 1;
    if (index >= 0 && index < length && !seen.has(index)) {
      seen.add(index);
      order.push(index);
    }
  }
  return order;
}

async function rerankWindow(
  query: string,
  window: SearchResult[],
  opts: ListwiseRerankOpts,
): Promise<SearchResult[]> {
  try {
    const system = [
      'You are a search reranker.',
      'Rank passages by relevance to the query.',
      'Output only the permutation as [n] > [n] > ... using every passage index exactly once.',
    ].join(' ');
    const passages = window
      .map((r, i) => `[${i + 1}] ${(r.chunk_text || r.title || '').slice(0, MAX_PASSAGE_CHARS)}`)
      .join('\n\n');
    const text = `Query: ${query}\n\nPassages:\n${passages}`;
    const chatFn = opts.chatFn ?? chat;
    const result = await chatFn({
      system,
      messages: [{ role: 'user', content: [{ type: 'text', text }] }],
      maxTokens: opts.maxTokens ?? DEFAULT_MAX_TOKENS,
      ...(opts.model ? { model: opts.model } : {}),
    });
    const order = parsePermutation(result.text, window.length);
    if (order.length === 0) throw new Error('listwise reranker returned no valid indices');

    const seen = new Set(order);
    return [
      ...order.map(i => window[i]!),
      ...window.filter((_, i) => !seen.has(i)),
    ];
  } catch (err) {
    logFailure(query, opts, window.length, err);
    return window;
  }
}

export async function applyListwiseRerank(
  query: string,
  results: SearchResult[],
  opts: ListwiseRerankOpts,
): Promise<SearchResult[]> {
  if (!opts.enabled || results.length <= 1) return results;

  try {
    const topN = opts.topN ?? DEFAULT_TOP_N;
    if (topN <= 1) return results;

    const head = results.slice(0, topN);
    const tail = results.slice(topN);
    const windowSize = opts.windowSize ?? DEFAULT_WINDOW_SIZE;
    const step = opts.step ?? DEFAULT_STEP;
    if (windowSize <= 1 || step <= 0) return results;

    if (head.length <= windowSize) {
      const reordered = await rerankWindow(query, head, opts);
      return [...reordered, ...tail];
    }

    const reorderedHead = [...head];
    for (let start = head.length - windowSize; start > 0; start -= step) {
      const window = await rerankWindow(query, reorderedHead.slice(start, start + windowSize), opts);
      reorderedHead.splice(start, window.length, ...window);
    }
    const firstWindow = await rerankWindow(query, reorderedHead.slice(0, windowSize), opts);
    reorderedHead.splice(0, firstWindow.length, ...firstWindow);

    return [...reorderedHead, ...tail];
  } catch (err) {
    logFailure(query, opts, Math.min(opts.topN ?? DEFAULT_TOP_N, results.length), err);
    return results;
  }
}

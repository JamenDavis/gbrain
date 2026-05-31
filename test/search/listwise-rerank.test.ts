import { describe, expect, test } from 'bun:test';
import { applyListwiseRerank, type ListwiseRerankOpts } from '../../src/core/search/listwise-rerank.ts';
import type { ChatResult } from '../../src/core/ai/gateway.ts';
import type { SearchResult } from '../../src/core/types.ts';

function makeResult(slug: string): SearchResult {
  return {
    slug,
    page_id: 0,
    title: slug,
    type: 'note',
    chunk_text: `chunk ${slug}`,
    chunk_source: 'compiled_truth',
    chunk_id: 0,
    chunk_index: 0,
    score: 1,
    stale: false,
  };
}

function chatResult(text: string): ChatResult {
  return {
    text,
    blocks: [{ type: 'text', text }],
    stopReason: 'end',
    usage: {
      input_tokens: 0,
      output_tokens: 0,
      cache_read_tokens: 0,
      cache_creation_tokens: 0,
    },
    model: 'test:model',
    providerId: 'test',
  };
}

describe('applyListwiseRerank', () => {
  test('valid permutation reorders the head and preserves the tail', async () => {
    const results = ['a', 'b', 'c', 'tail'].map(makeResult);
    const opts: ListwiseRerankOpts = {
      enabled: true,
      topN: 3,
      chatFn: async () => chatResult('[2] > [3] > [1]'),
    };

    const out = await applyListwiseRerank('q', results, opts);

    expect(out.map(r => r.slug)).toEqual(['b', 'c', 'a', 'tail']);
    expect(new Set(out).size).toBe(results.length);
    expect(out.map(r => r.slug).sort()).toEqual(results.map(r => r.slug).sort());
  });

  test('throwing chatFn returns input order unchanged', async () => {
    const results = ['a', 'b', 'c'].map(makeResult);
    const out = await applyListwiseRerank('q', results, {
      enabled: true,
      chatFn: async () => {
        throw new Error('upstream down');
      },
    });

    expect(out).toEqual(results);
  });

  test('malformed permutation returns input order unchanged', async () => {
    const results = ['a', 'b', 'c'].map(makeResult);
    const out = await applyListwiseRerank('q', results, {
      enabled: true,
      chatFn: async () => chatResult('not a permutation'),
    });

    expect(out).toEqual(results);
  });

  test('omitted index is appended without dropping results', async () => {
    const results = ['a', 'b', 'c'].map(makeResult);
    const out = await applyListwiseRerank('q', results, {
      enabled: true,
      topN: 3,
      chatFn: async () => chatResult('[2] > [1]'),
    });

    expect(out.map(r => r.slug)).toEqual(['b', 'a', 'c']);
    expect(new Set(out).size).toBe(results.length);
  });

  test('enabled=false passes through unchanged and does not call chatFn', async () => {
    const results = ['a', 'b'].map(makeResult);
    let called = false;

    const out = await applyListwiseRerank('q', results, {
      enabled: false,
      chatFn: async () => {
        called = true;
        return chatResult('[2] > [1]');
      },
    });

    expect(out).toEqual(results);
    expect(called).toBe(false);
  });
});

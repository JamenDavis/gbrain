import { describe, test, expect, beforeAll, afterAll } from 'bun:test';
import { PGLiteEngine } from '../../src/core/pglite-engine.ts';
import { configureGateway } from '../../src/core/ai/gateway.ts';
import type { BrainEngine } from '../../src/core/engine.ts';
import type { ChunkInput } from '../../src/core/types.ts';
import { hasDatabase, setupDB, teardownDB } from '../e2e/helpers.ts';

const DIM = 1536;
const QUERY_TERM = 'underfilltoken';
const PAGE_SIZE = 5;

function basisEmbedding(idx: number): Float32Array {
  const e = new Float32Array(DIM);
  e[idx % DIM] = 1.0;
  return e;
}

function gradedEmb(cos: number, otherDim: number): Float32Array {
  const e = new Float32Array(DIM);
  e[0] = cos;
  e[otherDim] = Math.sqrt(Math.max(0, 1 - cos * cos));
  return e;
}

async function seedUnderfillCorpus(engine: BrainEngine): Promise<void> {
  await engine.putPage('notes/dense-page', {
    type: 'note',
    title: 'Dense Page',
    compiled_truth: 'dense page',
    timeline: '',
  });
  const denseChunks: ChunkInput[] = Array.from({ length: 120 }, (_, i) => ({
    chunk_index: i,
    chunk_text: `${QUERY_TERM} ${QUERY_TERM} ${QUERY_TERM} dense chunk ${i}`,
    chunk_source: 'compiled_truth',
    embedding: gradedEmb(0.99, 10 + (i % 100)),
    token_count: 5,
  }));
  await engine.upsertChunks('notes/dense-page', denseChunks);

  for (let i = 0; i < 15; i++) {
    const slug = `notes/single-${String(i).padStart(2, '0')}`;
    await engine.putPage(slug, {
      type: 'note',
      title: `Single ${i}`,
      compiled_truth: `${QUERY_TERM} single ${i}`,
      timeline: '',
    });
    await engine.upsertChunks(slug, [{
      chunk_index: 0,
      chunk_text: `${QUERY_TERM} single ${i}`,
      chunk_source: 'compiled_truth',
      embedding: gradedEmb(0.50, 200 + i),
      token_count: 3,
    }]);
  }
}

function expectFilledDistinctPage(results: Array<{ slug: string }>): void {
  const slugs = results.map(r => r.slug);
  expect(slugs).toHaveLength(PAGE_SIZE);
  expect(new Set(slugs).size).toBe(PAGE_SIZE);
}

describe('PGLite search deep pagination after per-page pooling', () => {
  let engine: PGLiteEngine;

  beforeAll(async () => {
    configureGateway({
      embedding_model: 'openai:text-embedding-3-large',
      embedding_dimensions: DIM,
      env: { ...process.env },
    });
    engine = new PGLiteEngine();
    await engine.connect({});
    await engine.initSchema();
    await seedUnderfillCorpus(engine);
  }, 60_000);

  afterAll(async () => {
    await engine.disconnect();
  });

  test('searchVector fills a deep page even when one page owns many top chunks', async () => {
    const results = await engine.searchVector(basisEmbedding(0), {
      limit: PAGE_SIZE,
      offset: PAGE_SIZE,
      detail: 'high',
    });
    expectFilledDistinctPage(results);
  });

  test('searchKeyword fills a deep page even when one page owns many top chunks', async () => {
    const results = await engine.searchKeyword(QUERY_TERM, {
      limit: PAGE_SIZE,
      offset: PAGE_SIZE,
      detail: 'high',
    });
    expectFilledDistinctPage(results);
  });
});

const describePgParity = hasDatabase() ? describe : describe.skip;

describePgParity('Postgres/PGLite parity - deep pagination after pooling', () => {
  let pgEngine: BrainEngine;
  let pgliteEngine: PGLiteEngine;

  beforeAll(async () => {
    configureGateway({
      embedding_model: 'openai:text-embedding-3-large',
      embedding_dimensions: DIM,
      env: { ...process.env },
    });
    pgEngine = await setupDB();
    await seedUnderfillCorpus(pgEngine);

    pgliteEngine = new PGLiteEngine();
    await pgliteEngine.connect({});
    await pgliteEngine.initSchema();
    await seedUnderfillCorpus(pgliteEngine);
  }, 90_000);

  afterAll(async () => {
    await pgliteEngine.disconnect();
    await teardownDB();
  }, 30_000);

  test('searchVector returns the same distinct-page count', async () => {
    const pg = await pgEngine.searchVector(basisEmbedding(0), {
      limit: PAGE_SIZE,
      offset: PAGE_SIZE,
      detail: 'high',
    });
    const pglite = await pgliteEngine.searchVector(basisEmbedding(0), {
      limit: PAGE_SIZE,
      offset: PAGE_SIZE,
      detail: 'high',
    });

    expect(pg.length).toBe(pglite.length);
    expectFilledDistinctPage(pg);
  });

  test('searchKeyword returns the same distinct-page count', async () => {
    const pg = await pgEngine.searchKeyword(QUERY_TERM, {
      limit: PAGE_SIZE,
      offset: PAGE_SIZE,
      detail: 'high',
    });
    const pglite = await pgliteEngine.searchKeyword(QUERY_TERM, {
      limit: PAGE_SIZE,
      offset: PAGE_SIZE,
      detail: 'high',
    });

    expect(pg.length).toBe(pglite.length);
    expectFilledDistinctPage(pg);
  });
});

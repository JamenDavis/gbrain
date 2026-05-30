import { describe, expect, test } from 'bun:test';
import {
  parseKnobGrid,
  runSweep,
} from '../src/commands/eval-sweep.ts';
import type { NamedThingQuestion, SearchFn } from '../src/eval/retrieval-quality/harness.ts';
import type { SearchPerCallOpts } from '../src/core/search/mode.ts';

describe('parseKnobGrid', () => {
  test('builds the cartesian product of knob values', () => {
    const { combos } = parseKnobGrid([
      'rrf_k=10,20,60',
      'cosine_blend_rrf_weight=0.5,0.7',
    ]);

    expect(combos).toHaveLength(6);
    expect(combos).toEqual([
      { rrf_k: 10, cosine_blend_rrf_weight: 0.5 },
      { rrf_k: 10, cosine_blend_rrf_weight: 0.7 },
      { rrf_k: 20, cosine_blend_rrf_weight: 0.5 },
      { rrf_k: 20, cosine_blend_rrf_weight: 0.7 },
      { rrf_k: 60, cosine_blend_rrf_weight: 0.5 },
      { rrf_k: 60, cosine_blend_rrf_weight: 0.7 },
    ]);
  });

  test('rejects unknown knobs', () => {
    expect(() => parseKnobGrid(['not_a_knob=1'])).toThrow(/Unknown knob/);
  });

  test('rejects grids over the hard cap', () => {
    const values = Array.from({ length: 257 }, (_, i) => String(i)).join(',');
    expect(() => parseKnobGrid([`rrf_k=${values}`])).toThrow(/256/);
  });

  test('rejects non-numeric values', () => {
    expect(() => parseKnobGrid(['rrf_k=10,nope'])).toThrow(/non-numeric/);
  });
});

describe('runSweep', () => {
  test('ranks combinations by the selected macro metric and computes gate status', async () => {
    const questions: NamedThingQuestion[] = [
      { family: 'title-substring', query: 'title query', relevant: ['title-good'] },
      { family: 'alias-synonym', query: 'alias query', relevant: ['alias-good'] },
      { family: 'multi-chunk-dilution', query: 'dilution query', relevant: ['dilution-good'] },
    ];
    const combos: SearchPerCallOpts[] = [
      { rrf_k: 10 },
      { rrf_k: 20 },
    ];
    const searchFnFor = (combo: SearchPerCallOpts): SearchFn => async (query) => {
      const slug = query.split(' ')[0] + '-good';
      if (combo.rrf_k === 20) return [slug, 'other'];
      return ['other', slug];
    };

    const results = await runSweep(questions, combos, searchFnFor, 'hit1');

    expect(results).toHaveLength(2);
    expect(results[0].combo).toEqual({ rrf_k: 20 });
    expect(results[0].metric).toBe(1);
    expect(results[0].gatePass).toBe(true);
    expect(results[1].combo).toEqual({ rrf_k: 10 });
    expect(results[1].metric).toBe(0);
    expect(results[1].gatePass).toBe(false);
    expect(results[1].breaches.length).toBeGreaterThan(0);
  });
});

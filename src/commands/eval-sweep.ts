import { readFileSync } from 'fs';
import type { BrainEngine } from '../core/engine.ts';
import { hybridSearch } from '../core/search/hybrid.ts';
import type { SearchPerCallOpts } from '../core/search/mode.ts';
import {
  evaluateGate,
  parseQuestionsJsonl,
  runRetrievalQuality,
  type FamilyReport,
  type NamedThingQuestion,
  type SearchFn,
} from '../eval/retrieval-quality/harness.ts';

export type SweepMetric = 'mrr' | 'hit1' | 'hit3';

export interface SweepResult {
  combo: SearchPerCallOpts;
  metric: number;
  gatePass: boolean;
  breaches: unknown[];
}

const MAX_COMBINATIONS = 256;

const TUNABLE_KNOBS = [
  'rrf_k',
  'compiled_truth_boost',
  'backlink_boost_coef',
  'alias_resolved_boost',
  'alias_hop_present_boost',
  'cosine_blend_rrf_weight',
  'cosine_blend_cosine_weight',
  'intent_entity_keyword_weight',
  'intent_entity_vector_weight',
  'intent_entity_exact_match_boost',
  'intent_temporal_keyword_weight',
  'intent_temporal_vector_weight',
  'intent_temporal_exact_match_boost',
  'intent_event_keyword_weight',
  'intent_event_vector_weight',
  'intent_event_exact_match_boost',
  'graph_adjacency_boost',
  'graph_cross_source_boost',
  'graph_session_demote',
  'floor_ratio',
  'title_boost',
] as const satisfies readonly (keyof SearchPerCallOpts)[];

type TunableKnob = typeof TUNABLE_KNOBS[number];

const KNOB_SET = new Set<string>(TUNABLE_KNOBS);

export function parseKnobGrid(knobArgs: string[]): { combos: SearchPerCallOpts[] } {
  if (knobArgs.length === 0) throw new Error('At least one --knob is required');

  const parsed: Array<{ name: TunableKnob; values: number[] }> = [];
  let count = 1;
  for (const arg of knobArgs) {
    const eq = arg.indexOf('=');
    if (eq <= 0) throw new Error(`Invalid --knob ${arg}; expected name=v1,v2`);
    const name = arg.slice(0, eq) as TunableKnob;
    if (!KNOB_SET.has(name)) throw new Error(`Unknown knob: ${name}`);

    const rawValues = arg.slice(eq + 1).split(',').map(v => v.trim());
    if (rawValues.length === 0 || rawValues.some(v => v === '')) {
      throw new Error(`Knob ${name} must include at least one value`);
    }

    const values = rawValues.map(v => parseKnobValue(name, v));
    count *= values.length;
    if (count > MAX_COMBINATIONS) {
      throw new Error(`Grid has ${count} combinations; hard cap is ${MAX_COMBINATIONS}`);
    }
    parsed.push({ name, values });
  }

  let combos: SearchPerCallOpts[] = [{}];
  for (const { name, values } of parsed) {
    const next: SearchPerCallOpts[] = [];
    for (const combo of combos) {
      for (const value of values) {
        next.push({ ...combo, [name]: value });
      }
    }
    combos = next;
  }
  return { combos };
}

function parseKnobValue(name: TunableKnob, raw: string): number {
  const value = Number(raw);
  if (!Number.isFinite(value)) throw new Error(`Knob ${name} has non-numeric value "${raw}"`);
  if (name === 'rrf_k' && !Number.isInteger(value)) {
    throw new Error(`Knob ${name} has non-integer value "${raw}"`);
  }
  return value;
}

export async function runSweep(
  questions: NamedThingQuestion[],
  combos: SearchPerCallOpts[],
  searchFnFor: (combo: SearchPerCallOpts) => SearchFn,
  metric: SweepMetric,
): Promise<SweepResult[]> {
  const results: SweepResult[] = [];
  for (const combo of combos) {
    const report = await runRetrievalQuality(questions, searchFnFor(combo));
    const gate = evaluateGate(report);
    results.push({
      combo,
      metric: macroMetric(report.families, metric),
      gatePass: gate.pass,
      breaches: gate.breaches,
    });
  }
  results.sort((a, b) => b.metric - a.metric);
  return results;
}

function macroMetric(families: FamilyReport[], metric: SweepMetric): number {
  if (families.length === 0) return 0;
  const key = metric === 'hit1' ? 'hit_at_1' : metric === 'hit3' ? 'hit_at_3' : 'mrr';
  return families.reduce((sum, f) => sum + f[key], 0) / families.length;
}

export async function runEvalSweep(engine: BrainEngine, args: string[]): Promise<void> {
  let fixture: string | undefined;
  let metric: SweepMetric = 'mrr';
  let sourceId: string | undefined;
  let limit = 10;
  let json = false;
  const knobArgs: string[] = [];

  for (let i = 0; i < args.length; i++) {
    const arg = args[i];
    if (arg === '--json') {
      json = true;
    } else if (arg === '--knob') {
      knobArgs.push(takeArg(args, ++i, '--knob'));
    } else if (arg === '--metric') {
      metric = parseMetric(takeArg(args, ++i, '--metric'));
    } else if (arg === '--source') {
      sourceId = takeArg(args, ++i, '--source');
    } else if (arg === '--limit') {
      limit = parseLimit(takeArg(args, ++i, '--limit'));
    } else if (arg.startsWith('--')) {
      usage(`Unknown option: ${arg}`);
    } else if (!fixture) {
      fixture = arg;
    } else {
      usage(`Unexpected argument: ${arg}`);
    }
  }

  if (!fixture) usage('Missing fixture.jsonl');

  let questions: NamedThingQuestion[];
  try {
    questions = parseQuestionsJsonl(readFileSync(fixture, 'utf8'));
  } catch (e) {
    usage(`Cannot read fixture: ${e instanceof Error ? e.message : String(e)}`);
  }

  let combos: SearchPerCallOpts[];
  try {
    combos = parseKnobGrid(knobArgs).combos;
  } catch (e) {
    usage(e instanceof Error ? e.message : String(e));
  }

  const results = await runSweep(
    questions,
    combos,
    (combo) => async (q: string) => (await hybridSearch(engine, q, {
      limit,
      ...(sourceId ? { sourceId } : {}),
      searchKnobOverrides: combo,
    })).map(r => r.slug),
    metric,
  );

  if (json) {
    console.log(JSON.stringify({ schema_version: 1, metric, results }, null, 2));
    return;
  }

  printHuman(metric, results);
}

function takeArg(args: string[], index: number, flag: string): string {
  const value = args[index];
  if (!value || value.startsWith('--')) usage(`Missing value for ${flag}`);
  return value;
}

function parseMetric(value: string): SweepMetric {
  if (value === 'mrr' || value === 'hit1' || value === 'hit3') return value;
  usage(`Invalid --metric ${value}; expected mrr, hit1, or hit3`);
}

function parseLimit(value: string): number {
  const n = Number(value);
  if (!Number.isInteger(n) || n <= 0) usage(`Invalid --limit ${value}; expected a positive integer`);
  return n;
}

function usage(message: string): never {
  console.error(`${message}\nUsage: gbrain eval sweep <fixture.jsonl> --knob <name>=<v1,v2,...> [--knob <name>=...] [--metric mrr|hit1|hit3] [--source <id>] [--limit N] [--json]`);
  process.exit(2);
}

function printHuman(metric: SweepMetric, results: SweepResult[]): void {
  const top = results[0];
  const bestPassing = results.find(r => r.gatePass);

  if (top) {
    console.log(`TOP METRIC: ${formatCombo(top.combo)}  ${metric}=${top.metric.toFixed(4)}  GATE ${top.gatePass ? 'PASS' : 'FAIL'}`);
  }
  if (bestPassing) {
    console.log(`BEST PASSING: ${formatCombo(bestPassing.combo)}  ${metric}=${bestPassing.metric.toFixed(4)}  GATE PASS`);
  } else {
    console.log('BEST PASSING: none (all combinations breached the gate)');
  }
  console.log('');
  console.log(`combo\t${metric}\tgate`);
  for (const r of results) {
    console.log(`${formatCombo(r.combo)}\t${r.metric.toFixed(4)}\tGATE ${r.gatePass ? 'PASS' : 'FAIL'}`);
  }
}

function formatCombo(combo: SearchPerCallOpts): string {
  return Object.entries(combo).map(([k, v]) => `${k}=${v}`).join(', ');
}

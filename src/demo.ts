import { writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { z } from 'zod';
import { run, type RunResult } from './main.ts';

type Scenario = {
  name: string;
  system: string;
  query: string;
  schema: z.ZodObject<z.ZodRawShape>;
  schemaOptions?: { stringMaxLength?: number; numberMaxLength?: number };
  expected: Record<string, string | number>;
};

const scenarios: Scenario[] = [
  {
    name: 'Person',
    system: 'You are a helpful assistant.',
    query: 'Alice is 30 years old.',
    schema: z.object({ name: z.string(), age: z.number() }),
    schemaOptions: { stringMaxLength: 20, numberMaxLength: 3 },
    expected: { name: 'Alice', age: 30 },
  },
  {
    name: 'Book',
    system: 'You are a helpful assistant.',
    query: "The book 'Dune' was published in 1965.",
    schema: z.object({ title: z.string(), year: z.number() }),
    schemaOptions: { stringMaxLength: 30, numberMaxLength: 4 },
    expected: { title: 'Dune', year: 1965 },
  },
  {
    name: 'Animal',
    system: 'You are a helpful assistant.',
    query: 'A cat named Whiskers is 5 years old.',
    schema: z.object({ species: z.string(), age: z.number() }),
    schemaOptions: { stringMaxLength: 20, numberMaxLength: 3 },
    expected: { species: 'cat', age: 5 },
  },
];

type Outcome = {
  scenario: Scenario;
  result?: RunResult;
  error?: string;
  passed: boolean;
  mismatches: string[];
};

function compare(expected: Record<string, unknown>, actual: unknown): string[] {
  const mismatches: string[] = [];
  const a = (actual ?? {}) as Record<string, unknown>;
  for (const [k, v] of Object.entries(expected)) {
    const got = a[k];
    const same =
      typeof v === 'string' && typeof got === 'string'
        ? got.toLowerCase() === v.toLowerCase()
        : got === v;
    if (!same) mismatches.push(`${k}: expected ${JSON.stringify(v)}, got ${JSON.stringify(got)}`);
  }
  return mismatches;
}

const outcomes: Outcome[] = [];
for (const s of scenarios) {
  console.log(`\n[${s.name}] ${s.query}`);
  try {
    const result = await run({
      schema: s.schema,
      system: s.system,
      query: s.query,
      schemaOptions: s.schemaOptions,
    });
    const mismatches = compare(s.expected, result.parsed);
    const passed = mismatches.length === 0;
    console.log(`  output : ${result.output}`);
    console.log(`  status : ${passed ? 'PASS' : 'FAIL'} (${result.elapsedMs}ms)`);
    for (const m of mismatches) console.log(`    - ${m}`);
    outcomes.push({ scenario: s, result, passed, mismatches });
  } catch (e) {
    const error = (e as Error).message;
    console.log(`  ERROR  : ${error}`);
    outcomes.push({ scenario: s, error, passed: false, mismatches: [] });
  }
}

const passCount = outcomes.filter((o) => o.passed).length;
console.log(`\n${passCount}/${outcomes.length} scenarios passed.`);

function describeSchema(s: z.ZodObject<z.ZodRawShape>): string {
  const shape = s.shape;
  const lines = Object.entries(shape).map(([k, v]) => {
    let type = 'unknown';
    if (v instanceof z.ZodString) type = 'string';
    else if (v instanceof z.ZodNumber) type = 'number';
    return `  ${k}: z.${type}(),`;
  });
  return ['z.object({', ...lines, '})'].join('\n');
}

function renderOutcome(o: Outcome): string {
  const s = o.scenario;
  const status = o.passed ? 'pass' : 'fail';
  const parts: string[] = [
    `### ${s.name} — ${status}`,
    '',
    `- **System**: ${s.system}`,
    `- **Query**: ${s.query}`,
    `- **Expected**: \`${JSON.stringify(s.expected)}\``,
    '',
    '**Schema**',
    '',
    '```ts',
    describeSchema(s.schema),
    '```',
    '',
  ];
  if (o.result) {
    parts.push(
      '**Generated output**',
      '',
      '```json',
      o.result.output,
      '```',
      '',
      `**Parsed**: \`${JSON.stringify(o.result.parsed)}\` (${o.result.elapsedMs}ms, ${o.result.tokens.length} tokens)`,
      '',
    );
    if (o.mismatches.length > 0) {
      parts.push('**Mismatches**:', '', ...o.mismatches.map((m) => `- ${m}`), '');
    }
  } else {
    parts.push(`**Error**: ${o.error}`, '');
  }
  return parts.join('\n');
}

const md = `# Grammar-constrained decoding demo

A reproduction of the technique from [_Grammar-Constrained Decoding for Structured NLP Tasks without Finetuning_](https://arxiv.org/pdf/2305.13971) (arXiv:2305.13971), running [SmolLM2-135M-Instruct](https://huggingface.co/lilmeaty/SmolLM2-135M-Instruct) on top of [transformers.js](https://github.com/huggingface/transformers.js) in Node.js.

From the model card:

> The instruct model additionally supports tasks such as text rewriting, summarization and function calling (for the 1.7B) thanks to datasets developed by Argilla such as Synth-APIGen-v0.1.

Note that **function calling is only available on the 1.7B variant**, not on the 135M used here. The point of this demo is that **grammar-constrained decoding at inference time can fill that gap**: by masking logits with a zod-derived grammar, even a tiny model that was never trained for structured output is forced to emit a schema-valid JSON object. No fine-tuning, no "reply with JSON" in the system prompt — purely a decoder-side technique.

## Usage

\`\`\`bash
pnpm demo
\`\`\`

Each run regenerates this README with the latest results.

## Results — ${passCount} / ${outcomes.length} scenarios passed

${outcomes.map(renderOutcome).join('\n')}`;

const outPath = join(process.cwd(), 'README.md');
writeFileSync(outPath, md);
console.log(`\nWrote ${outPath}`);

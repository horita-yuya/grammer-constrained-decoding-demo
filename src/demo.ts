// Demo entry point: query + grammar template → grammar-constrained output.
//
// Usage:
//   pnpm demo
//   pnpm demo "Tell me about a person named Bob who is 42 years old"

import { generateConstrained } from './decode.ts';
import type { Grammar } from './grammar.ts';

const userQuery =
  process.argv.slice(2).join(' ') ||
  'Invent a fictional character named Alice who is 30 years old.';

const grammar: Grammar = [
  { literal: '{"name": "' },
  { type: 'string', maxLength: 20 },
  { literal: '", "age": ' },
  { type: 'number', maxLength: 3 },
  { literal: '}' },
];

const messages = [
  {
    role: 'system' as const,
    content:
      'You are a JSON-only assistant. Reply with a single JSON object having keys "name" (string) and "age" (integer). No extra text.',
  },
  { role: 'user' as const, content: userQuery },
];

console.log('Query   :', userQuery);
console.log('Grammar :', JSON.stringify(grammar));
console.log('Decoding...');

const t0 = Date.now();
const { output, complete, tokens } = await generateConstrained({
  messages,
  grammar,
  maxNewTokens: 60,
  verbose: process.env.VERBOSE === '1',
});
const ms = Date.now() - t0;

console.log('\nOutput  :', output);
console.log('Complete:', complete);
console.log('Tokens  :', tokens.length, `(in ${ms}ms)`);

try {
  const parsed: unknown = JSON.parse(output);
  console.log('Parsed  :', parsed);
} catch (e) {
  console.log('Parse error:', (e as Error).message);
}

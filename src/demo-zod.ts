// Same as demo.ts but the grammar is derived from a zod schema.

import { z } from 'zod';
import { generateConstrained } from './decode.ts';
import { zodObjectToGrammar } from './schema.ts';

const Character = z.object({
  name: z.string(),
  age: z.number(),
});

const grammar = zodObjectToGrammar(Character, { stringMaxLength: 20, numberMaxLength: 3 });

const userQuery =
  process.argv.slice(2).join(' ') ||
  'Invent a fictional character named Bob who is 42 years old.';

const messages = [
  {
    role: 'system' as const,
    content: 'Hello',
  },
  { role: 'user' as const, content: userQuery },
];

console.log('Query  :', userQuery);
console.log('Schema :', 'z.object({ name: z.string(), age: z.number() })');
console.log('Decoding...');

const t0 = Date.now();
const { output, complete } = await generateConstrained({
  messages,
  grammar,
  maxNewTokens: 60,
});
const ms = Date.now() - t0;

console.log('\nOutput   :', output);
console.log('Complete :', complete, `(in ${ms}ms)`);

const parsed = Character.parse(JSON.parse(output));
console.log('Validated:', parsed);

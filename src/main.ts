import type { z } from 'zod';
import { generateConstrained } from './decode.ts';
import { zodObjectToGrammar, type ZodToGrammarOptions } from './schema.ts';

export type RunInput = {
  schema: z.ZodObject<z.ZodRawShape>;
  system: string;
  query: string;
  schemaOptions?: ZodToGrammarOptions;
  maxNewTokens?: number;
  modelId?: string;
};

export type RunResult = {
  output: string;
  complete: boolean;
  tokens: number[];
  parsed: unknown;
  elapsedMs: number;
};

export async function run({
  schema,
  system,
  query,
  schemaOptions = { stringMaxLength: 20, numberMaxLength: 3 },
  maxNewTokens = 60,
  modelId,
}: RunInput): Promise<RunResult> {
  const grammar = zodObjectToGrammar(schema, schemaOptions);
  const messages = [
    { role: 'system' as const, content: system },
    { role: 'user' as const, content: query },
  ];

  const t0 = Date.now();
  const { output, complete, tokens } = await generateConstrained({
    messages,
    grammar,
    maxNewTokens,
    modelId,
  });
  const elapsedMs = Date.now() - t0;

  const parsed = schema.parse(JSON.parse(output));
  return { output, complete, tokens, parsed, elapsedMs };
}

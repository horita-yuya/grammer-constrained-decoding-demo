import {
  AutoTokenizer,
  AutoModelForCausalLM,
  Tensor,
  type PreTrainedTokenizer,
  type PreTrainedModel,
} from '@huggingface/transformers';
import {
  initialState,
  tryConsume,
  isComplete,
  requiredLiteral,
  type Grammar,
} from './grammar.ts';

type ChatMessage = { role: 'system' | 'user' | 'assistant'; content: string };

type LoadedModel = {
  modelId: string;
  tokenizer: PreTrainedTokenizer;
  model: PreTrainedModel;
  vocabStrings: string[];
  vocabSize: number;
  specialIds: Set<number>;
};

let cached: LoadedModel | null = null;

async function load(modelId: string): Promise<LoadedModel> {
  if (cached?.modelId === modelId) return cached;
  process.stderr.write(`[loading ${modelId}]\n`);
  const tokenizer = await AutoTokenizer.from_pretrained(modelId);
  const model = await AutoModelForCausalLM.from_pretrained(modelId, {
    dtype: 'fp32',
    device: 'cpu',
  });

  // Pre-decode every vocab entry once. Used for the mask check.
  const cfgAny = (model as unknown as { config?: { vocab_size?: number } }).config;
  const tokModelAny = (tokenizer as unknown as { model?: { vocab?: unknown[] } }).model;
  const vocabSize: number =
    cfgAny?.vocab_size ?? (Array.isArray(tokModelAny?.vocab) ? tokModelAny!.vocab!.length : 50000);

  const vocabStrings: string[] = new Array(vocabSize);
  for (let i = 0; i < vocabSize; i++) {
    try {
      vocabStrings[i] = tokenizer.decode([i], { skip_special_tokens: false });
    } catch {
      vocabStrings[i] = '';
    }
  }

  // Force-mask any tokenizer-declared special tokens.
  const specialIds = new Set<number>();
  const specialList = (tokenizer as unknown as { special_tokens?: string[] }).special_tokens ?? [];
  const tokToId = (tokenizer as unknown as {
    model?: { tokens_to_ids?: Map<string, number> };
  }).model?.tokens_to_ids;
  for (const t of specialList) {
    const id = tokToId?.get?.(t);
    if (typeof id === 'number') specialIds.add(id);
  }
  // Fallback: anything that looks like <|...|> is special.
  for (let i = 0; i < vocabSize; i++) {
    const s = vocabStrings[i];
    if (typeof s === 'string' && /^<\|.+\|>$/.test(s)) specialIds.add(i);
  }

  cached = { modelId, tokenizer, model, vocabStrings, vocabSize, specialIds };
  return cached;
}

function buildPromptIds(tokenizer: PreTrainedTokenizer, messages: ChatMessage[]): number[] {
  const ids = tokenizer.apply_chat_template(messages, {
    tokenize: true,
    add_generation_prompt: true,
    return_tensor: false,
  }) as number[] | bigint[];
  return ids.map((n) => Number(n));
}

function toLongTensor(ids: number[]): Tensor {
  const arr = BigInt64Array.from(ids.map((n) => BigInt(n)));
  return new Tensor('int64', arr, [1, ids.length]);
}

async function forwardLastLogits(model: PreTrainedModel, inputIds: number[]): Promise<Float32Array> {
  const idsT = toLongTensor(inputIds);
  const attnT = new Tensor(
    'int64',
    BigInt64Array.from(new Array(inputIds.length).fill(1n)),
    [1, inputIds.length],
  );
  const out = (await (model as unknown as (i: unknown) => Promise<{ logits: Tensor }>)({
    input_ids: idsT,
    attention_mask: attnT,
  }));
  const logits = out.logits;
  const [, seqLen, vocabSize] = logits.dims as [number, number, number];
  const start = (seqLen - 1) * vocabSize;
  const slice = (logits.data as Float32Array).subarray(start, start + vocabSize);
  return new Float32Array(slice);
}

function argmax(logits: Float32Array): { idx: number; val: number } {
  let bestIdx = 0;
  let bestVal = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    const v = logits[i]!;
    if (v > bestVal) {
      bestVal = v;
      bestIdx = i;
    }
  }
  return { idx: bestIdx, val: bestVal };
}

export type GenerateOptions = {
  modelId?: string;
  messages: ChatMessage[];
  grammar: Grammar;
  maxNewTokens?: number;
  verbose?: boolean;
};

export type GenerateResult = {
  output: string;
  complete: boolean;
  tokens: number[];
};

export async function generateConstrained({
  modelId = 'HuggingFaceTB/SmolLM2-135M-Instruct',
  messages,
  grammar,
  maxNewTokens = 80,
  verbose = false,
}: GenerateOptions): Promise<GenerateResult> {
  const ctx = await load(modelId);
  const { tokenizer, model, vocabStrings, vocabSize, specialIds } = ctx;

  const promptIds = buildPromptIds(tokenizer, messages);
  const inputIds = promptIds.slice();
  let grammarState = initialState();
  let output = '';

  for (let stepI = 0; stepI < maxNewTokens; stepI++) {
    if (isComplete(grammar, grammarState)) break;

    // Fast path: if the grammar is currently inside a literal slot, just emit
    // its characters by re-tokenizing the required string. This skips the
    // model forward, which is both faster and avoids quirks where no
    // single-token continuation matches the required literal.
    const forced = requiredLiteral(grammar, grammarState);
    if (forced !== null && forced.length > 0) {
      const forcedIds = tokenizer.encode(forced, { add_special_tokens: false }) as number[];
      for (const tid of forcedIds) {
        const piece = vocabStrings[tid] ?? '';
        const advanced = tryConsume(grammar, grammarState, piece);
        if (advanced === null) break; // BPE edge case → fall through to model
        inputIds.push(tid);
        grammarState = advanced;
        output += piece;
        if (verbose) process.stderr.write(`[forced ${JSON.stringify(piece)}]\n`);
        if (isComplete(grammar, grammarState)) break;
      }
      continue;
    }

    const logits = await forwardLastLogits(model, inputIds);

    let validCount = 0;
    for (let i = 0; i < vocabSize; i++) {
      if (specialIds.has(i)) {
        logits[i] = -Infinity;
        continue;
      }
      const s = vocabStrings[i];
      if (!s) {
        logits[i] = -Infinity;
        continue;
      }
      const ok = tryConsume(grammar, grammarState, s);
      if (ok === null) {
        logits[i] = -Infinity;
      } else {
        validCount++;
      }
    }

    if (validCount === 0) {
      if (verbose) process.stderr.write('[no valid tokens — stopping]\n');
      break;
    }

    const { idx: chosen, val } = argmax(logits);
    if (val === -Infinity) break;

    const piece = vocabStrings[chosen] ?? '';
    const advanced = tryConsume(grammar, grammarState, piece);
    if (advanced === null) break;

    inputIds.push(chosen);
    grammarState = advanced;
    output += piece;
    if (verbose) {
      process.stderr.write(`[step ${stepI}: ${JSON.stringify(piece)} (id=${chosen}, valid=${validCount})]\n`);
    }
  }

  return {
    output,
    complete: isComplete(grammar, grammarState),
    tokens: inputIds.slice(promptIds.length),
  };
}

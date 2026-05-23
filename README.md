# Grammar-constrained decoding demo

A reproduction of the technique from [_Grammar-Constrained Decoding for Structured NLP Tasks without Finetuning_](https://arxiv.org/pdf/2305.13971) (arXiv:2305.13971), running [SmolLM2-135M-Instruct](https://huggingface.co/lilmeaty/SmolLM2-135M-Instruct) on top of [transformers.js](https://github.com/huggingface/transformers.js) in Node.js.

From the model card:

> The instruct model additionally supports tasks such as text rewriting, summarization and function calling (for the 1.7B) thanks to datasets developed by Argilla such as Synth-APIGen-v0.1.

Note that **function calling is only available on the 1.7B variant**, not on the 135M used here. The point of this demo is that **grammar-constrained decoding at inference time can fill that gap**: by masking logits with a zod-derived grammar, even a tiny model that was never trained for structured output is forced to emit a schema-valid JSON object. No fine-tuning, no "reply with JSON" in the system prompt — purely a decoder-side technique.

## Usage

```bash
pnpm demo
```

Each run regenerates this README with the latest results.

## Results — 3 / 3 scenarios passed

### Person — pass

- **System**: You are a helpful assistant.
- **Query**: Alice is 30 years old.
- **Expected**: `{"name":"Alice","age":30}`

**Schema**

```ts
z.object({
  name: z.string(),
  age: z.number(),
})
```

**Generated output**

```json
{"name": "Alice", "age": 30}
```

**Parsed**: `{"name":"Alice","age":30}` (1028ms, 16 tokens)

### Book — pass

- **System**: You are a helpful assistant.
- **Query**: The book 'Dune' was published in 1965.
- **Expected**: `{"title":"Dune","year":1965}`

**Schema**

```ts
z.object({
  title: z.string(),
  year: z.number(),
})
```

**Generated output**

```json
{"title": "Dune", "year": 1965}
```

**Parsed**: `{"title":"Dune","year":1965}` (411ms, 19 tokens)

### Animal — pass

- **System**: You are a helpful assistant.
- **Query**: A cat named Whiskers is 5 years old.
- **Expected**: `{"species":"cat","age":5}`

**Schema**

```ts
z.object({
  species: z.string(),
  age: z.number(),
})
```

**Generated output**

```json
{"species": "cat", "age": 5}
```

**Parsed**: `{"species":"cat","age":5}` (201ms, 15 tokens)
# grammer-constrained-decoding-demo

export type LiteralSlot = { literal: string };
export type StringSlot = {
  type: 'string';
  maxLength?: number;
  alphabet?: RegExp;
};
export type NumberSlot = {
  type: 'number';
  maxLength?: number;
  allowNegative?: boolean;
};
export type GrammarSlot = LiteralSlot | StringSlot | NumberSlot;
export type Grammar = readonly GrammarSlot[];

export type GrammarState = {
  slotIndex: number;
  slotProgress: string;
};

const DEFAULT_STRING_ALPHABET = /^[A-Za-z0-9 ]$/;

export function initialState(): GrammarState {
  return { slotIndex: 0, slotProgress: '' };
}

export function step(template: Grammar, state: GrammarState, ch: string): GrammarState | null {
  let { slotIndex, slotProgress } = state;

  // Loop because exiting a variable-length slot (string/number) may need to
  // re-evaluate the same char in the next slot.
  for (let iter = 0; iter < 8; iter++) {
    if (slotIndex >= template.length) return null;
    const slot = template[slotIndex]!;

    if ('literal' in slot) {
      const expected = slot.literal[slotProgress.length];
      if (ch !== expected) return null;
      const nextProgress = slotProgress + ch;
      if (nextProgress.length === slot.literal.length) {
        return { slotIndex: slotIndex + 1, slotProgress: '' };
      }
      return { slotIndex, slotProgress: nextProgress };
    }

    if (slot.type === 'string') {
      const alphabet = slot.alphabet ?? DEFAULT_STRING_ALPHABET;
      const maxLen = slot.maxLength ?? 30;
      if (alphabet.test(ch)) {
        if (slotProgress.length >= maxLen) return null;
        return { slotIndex, slotProgress: slotProgress + ch };
      }
      // Not in the alphabet → try to exit and let the next slot consume `ch`.
      if (slotProgress.length === 0) return null;
      slotIndex += 1;
      slotProgress = '';
      continue;
    }

    if (slot.type === 'number') {
      const isDigit = ch >= '0' && ch <= '9';
      const maxLen = slot.maxLength ?? 6;
      const allowNeg = slot.allowNegative ?? false;
      if (isDigit) {
        if (slotProgress.replace('-', '').length >= maxLen) return null;
        return { slotIndex, slotProgress: slotProgress + ch };
      }
      if (allowNeg && ch === '-' && slotProgress === '') {
        return { slotIndex, slotProgress: '-' };
      }
      if (slotProgress === '' || slotProgress === '-') return null;
      slotIndex += 1;
      slotProgress = '';
      continue;
    }

    return null;
  }
  return null;
}

export function tryConsume(template: Grammar, state: GrammarState, str: string): GrammarState | null {
  let s: GrammarState | null = state;
  for (const ch of str) {
    s = step(template, s, ch);
    if (s === null) return null;
  }
  return s;
}

export function isComplete(template: Grammar, state: GrammarState): boolean {
  if (state.slotIndex >= template.length) return true;
  if (state.slotIndex === template.length - 1) {
    const slot = template[state.slotIndex]!;
    if ('type' in slot && slot.type === 'string' && state.slotProgress.length > 0) return true;
    if ('type' in slot && slot.type === 'number' && state.slotProgress.replace('-', '').length > 0) return true;
  }
  return false;
}

// If the grammar is currently inside a literal slot, returns the remaining
// characters of that literal so callers can short-circuit a model forward.
export function requiredLiteral(template: Grammar, state: GrammarState): string | null {
  if (state.slotIndex >= template.length) return null;
  const slot = template[state.slotIndex]!;
  if ('literal' in slot) return slot.literal.slice(state.slotProgress.length);
  return null;
}

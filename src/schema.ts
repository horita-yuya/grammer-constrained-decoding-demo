import { z } from 'zod';
import type { Grammar } from './grammar.ts';

export type ZodToGrammarOptions = {
  stringMaxLength?: number;
  numberMaxLength?: number;
};

export function zodObjectToGrammar(
  zodObject: z.ZodObject<z.ZodRawShape>,
  opts: ZodToGrammarOptions = {},
): Grammar {
  const stringMaxLen = opts.stringMaxLength ?? 30;
  const numberMaxLen = opts.numberMaxLength ?? 6;

  const shape = zodObject.shape;
  const keys = Object.keys(shape);
  const template: Grammar[number][] = [];
  template.push({ literal: '{' });
  keys.forEach((key, i) => {
    template.push({ literal: `"${key}": ` });
    const field = shape[key];
    if (field instanceof z.ZodString) {
      template.push({ literal: '"' });
      template.push({ type: 'string', maxLength: stringMaxLen });
      template.push({ literal: '"' });
    } else if (field instanceof z.ZodNumber) {
      template.push({ type: 'number', maxLength: numberMaxLen });
    } else {
      throw new Error(`Unsupported field type at "${key}"`);
    }
    if (i < keys.length - 1) template.push({ literal: ', ' });
  });
  template.push({ literal: '}' });
  return template;
}

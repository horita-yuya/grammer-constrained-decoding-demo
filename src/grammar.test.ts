import { test } from 'node:test';
import assert from 'node:assert/strict';
import { initialState, tryConsume, isComplete, type Grammar } from './grammar.ts';

const template: Grammar = [
  { literal: '{"name": "' },
  { type: 'string', maxLength: 20 },
  { literal: '", "age": ' },
  { type: 'number', maxLength: 3 },
  { literal: '}' },
];

test('valid full output is accepted', () => {
  const s = tryConsume(template, initialState(), '{"name": "Alice", "age": 30}');
  assert.notEqual(s, null);
  assert.ok(isComplete(template, s!));
});

test('garbage at start is rejected', () => {
  assert.equal(tryConsume(template, initialState(), 'X'), null);
});

test('missing closing brace is incomplete but valid prefix', () => {
  const s = tryConsume(template, initialState(), '{"name": "Bob", "age": 7');
  assert.notEqual(s, null);
  assert.equal(isComplete(template, s!), false);
});

test('extra chars after end is rejected', () => {
  const s = tryConsume(template, initialState(), '{"name": "Bob", "age": 7}');
  assert.ok(isComplete(template, s!));
  const more = tryConsume(template, s!, 'x');
  assert.equal(more, null);
});

test('non-digit in number slot rejected if no digits yet', () => {
  const s = tryConsume(template, initialState(), '{"name": "Bob", "age": ');
  assert.notEqual(s, null);
  const bad = tryConsume(template, s!, 'a');
  assert.equal(bad, null);
});

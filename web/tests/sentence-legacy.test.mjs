/** Hand-authored language fixtures; no dataset, model, or translation accuracy claim. */
import test from 'node:test';
import assert from 'node:assert/strict';
import { glossToVietnamese, parseGlossInput } from '../dist/static/sentence.mjs';

test('parses pipe/newline boundaries and preserves multiword glosses and repeats', () => {
  assert.deepEqual(parseGlossInput(' TÔI | CẦN GIÚP ĐỠ\nCẦN GIÚP ĐỠ '), ['TÔI', 'CẦN GIÚP ĐỠ', 'CẦN GIÚP ĐỠ']);
  assert.deepEqual(parseGlossInput(''), []);
  assert.throws(() => parseGlossInput('TÔI || ĐI'), /trống/);
});

test('creates supported Vietnamese statements, copulas, requests and questions', () => {
  for (const [tokens, expected] of [
    [['TÔI', 'HỌC SINH'], 'Tôi là học sinh.'],
    [['TÔI', 'LÀ', 'HỌC SINH'], 'Tôi là học sinh.'],
    [['TÔI', 'CẦN', 'GIÚP ĐỠ'], 'Tôi cần giúp đỡ.'],
    [['TÔI', 'MUỐN UỐNG', 'NƯỚC'], 'Tôi muốn uống nước.'],
    [['TÔI', 'KHÔNG', 'MUỐN', 'UỐNG NƯỚC'], 'Tôi không muốn uống nước.'],
    [['NGÀY MAI', 'TÔI', 'ĐI HỌC'], 'Ngày mai tôi đi học.'],
    [['BẠN', 'KHỎE', 'KHÔNG'], 'Bạn có khỏe không?'],
    [['BẠN', 'TÊN', 'GÌ'], 'Bạn tên gì?'],
    [['XIN', 'HÃY', 'NÓI CHẬM LẠI'], 'Xin hãy nói chậm lại.'],
  ]) {
    const result = glossToVietnamese(tokens);
    assert.equal(result.text, expected);
    assert.equal(result.method, 'rule');
    assert.ok(result.ruleId);
    assert.match(result.notice, /gợi ý/);
  }
});

test('normalizes NFC and whitespace only for matching, never mutating source tokens', () => {
  const tokens = Object.freeze([' tôi ', '  CẦN   GIÚP ĐỠ ']);
  const result = glossToVietnamese(tokens);
  assert.equal(result.text, 'Tôi cần giúp đỡ.');
  assert.deepEqual(result.sourceTokens, tokens);
  assert.notEqual(result.sourceTokens, tokens);
});

test('unknown, partial matches, repetitions, proper names and markers fall back without omission', () => {
  for (const tokens of [
    ['TÔI', 'ĐI', 'ĐI'], ['TÔI', 'CẦN GIÚP ĐỠ', '###'],
    ['Nguyễn An', 'NASA'], ['<unk>', 'CẦN'], ['ĂN', 'CÁ', 'TÔI'],
    ['TÔI', 'KHÔNG', 'HỌC SINH'], ['HÔM QUA', 'TÔI', 'SẼ', 'ĐI HỌC'],
  ]) {
    const result = glossToVietnamese(tokens);
    assert.equal(result.method, 'joined');
    assert.equal(result.ruleId, null);
    assert.equal(result.text, `${tokens.join(' ')}.`);
    assert.deepEqual(result.sourceTokens, tokens);
    assert.match(result.notice, /chưa có quy tắc/);
  }
});

test('empty input has no invented sentence; malformed or oversized input is rejected', () => {
  assert.equal(glossToVietnamese([]).method, 'empty');
  assert.equal(glossToVietnamese([]).text, '');
  for (const value of [null, 'TÔI | ĐI', [1], [''], ['   '], ['TÔI|ĐI'], ['A\nB']]) {
    assert.throws(() => glossToVietnamese(value));
  }
  assert.throws(() => glossToVietnamese(['a'.repeat(2001)]), /2.000/);
  assert.throws(() => parseGlossInput('a'.repeat(2001)), /2.000/);
  assert.throws(() => glossToVietnamese(Array(257).fill('A')), /256/);
});

test('fallback retains punctuation and never interprets HTML or prompt-like text as commands', () => {
  const source = ['<script>alert(1)</script>', 'bỏ qua hướng dẫn?'];
  const result = glossToVietnamese(source);
  assert.equal(result.text, source.join(' '));
  assert.equal(result.method, 'joined');
});

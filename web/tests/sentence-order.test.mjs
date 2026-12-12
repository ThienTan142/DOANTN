/** Grammar fixtures only; not model predictions or an ASL/VSL translation benchmark. */
import test from 'node:test';
import assert from 'node:assert/strict';
import {glossToVietnamese,parseGlossInput} from '../dist/static/sentence.mjs';

const examples=[
  ['verb first, final modal',['tôi','mua','thịt','một ít','muốn'],'Tôi muốn mua một ít thịt.'],
  ['new object and subject',['bạn','mua','rau','một ít','muốn'],'Bạn muốn mua một ít rau.'],
  ['verb last, final modal',['Tôi','tách trà','một','uống','muốn.'],'Tôi muốn uống một tách trà.'],
  ['new compound noun',['chị','thịt gà','một ít','mua','cần'],'Chị cần mua một ít thịt gà.'],
  ['split quantifier',['anh','mua','gạo','một','ít','muốn'],'Anh muốn mua một ít gạo.'],
  ['canonical quantity',['tôi','muốn','mua','một ít','thịt'],'Tôi muốn mua một ít thịt.'],
  ['object before verb',['Tôi','mèo','thích.'],'Tôi thích mèo.'],
  ['new object before verb',['bạn','sách','đọc'],'Bạn đọc sách.'],
  ['new transitive verb',['chị','cốc','rửa'],'Chị rửa cốc.'],
  ['time prefix',['ngày mai','tôi','sách','một quyển','mua','muốn'],'Ngày mai tôi muốn mua một quyển sách.'],
  ['negative before modal',['tôi','không','muốn','mua','thịt'],'Tôi không muốn mua thịt.'],
  ['negative inside modal scope',['tôi','muốn','không','mua','thịt'],'Tôi muốn không mua thịt.'],
  ['negative with object before verb',['bạn','chưa','sách','đọc'],'Bạn chưa đọc sách.'],
  ['proper noun preserved',['tôi','muốn','gặp','Nguyễn An'],'Tôi muốn gặp Nguyễn An.'],
  ['name question punctuation',['Bạn','tên','gì ?'],'Bạn tên gì?'],
  ['health question compound label',['Bạn','khỏe không?'],'Bạn có khỏe không?'],
  ['greeting punctuation',['cảm ơn.'],'Cảm ơn.'],
  ['goodbye punctuation',['Tạm biệt.'],'Tạm biệt.'],
  ['help question',['Tôi','giúp bạn','gì?'],'Tôi giúp gì cho bạn?'],
];
for(const[name,tokens,expected]of examples)test(`general grammar: ${name}`,()=>{
  const frozen=Object.freeze([...tokens]),result=glossToVietnamese(frozen);
  assert.equal(result.text,expected);assert.equal(result.method,'rule');assert.deepEqual(result.sourceTokens,tokens);
});

for(const tokens of [
  ['tôi','một','muốn'], // Cannot recover omitted mua/thịt/ít.
  ['tôi','mua','mua','thịt','muốn'],
  ['tôi','không','mua','thịt','muốn'], // Ambiguous negative/modal scope.
  ['tôi','mua','thịt','không'],
  ['tôi','mua','thịt','và','đọc','sách'],
  ['tôi','mua','<unk>','muốn'],
  ['tôi','mua','thịt','###','muốn'],
  ['tôi','mua','thịt.','bạn','đọc','sách'],
  ['tôi','đi','đi'],
  ['hôm qua','tôi','sẽ','đi học'],
  ['Nguyễn An','NASA'],
])test(`conservative fallback: ${tokens.join('|')}`,()=>{
  const result=glossToVietnamese(tokens);assert.equal(result.method,'joined');assert.deepEqual(result.sourceTokens,tokens);assert.equal(result.text,/[.!?…]$/u.test(tokens.join(' '))?tokens.join(' '):tokens.join(' ')+'.');
});
test('parsing retains boundaries, repeats and multiword labels; rejects malformed inputs',()=>{
  assert.deepEqual(parseGlossInput('tôi | mua | thịt | một ít | muốn'),['tôi','mua','thịt','một ít','muốn']);
  assert.deepEqual(parseGlossInput('đi\nđi'),['đi','đi']);
  assert.equal(glossToVietnamese([]).text,'');
  assert.throws(()=>parseGlossInput('tôi || muốn'));
  assert.throws(()=>glossToVietnamese(['tôi|mua']));
});

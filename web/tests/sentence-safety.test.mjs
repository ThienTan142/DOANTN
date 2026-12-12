// Real train text regressions plus counterexamples. No model/data lookup in production.
import test from 'node:test';
import assert from 'node:assert/strict';
import {glossToVietnamese} from '../dist/static/sentence.mjs';

for(const [tokens,text] of [
  [['Tôi','cờ','chơi','thích.'],'Tôi thích chơi cờ.'],
  [['Bạn','chim','ngắm','thích.'],'Bạn thích ngắm chim.'],
  [['Tôi','lớp','12','học'],'Tôi học lớp 12.'],
  [['bạn','lớp','5','học'],'Bạn học lớp 5.'],
  [['tôi','phòng','204','tìm'],'Tôi tìm phòng 204.'],
  [['chị','bóng đá','chơi','thích'],'Chị thích chơi bóng đá.'],
])test(`supported repair: ${tokens.join('|')}`,()=>{
  const result=glossToVietnamese(tokens);
  assert.equal(result.text,text);assert.equal(result.method,'rule');assert.equal(result.requiresReview,false);assert.deepEqual(result.sourceTokens,tokens);
});

const unsafe=[
 ['Bạn','biết','tôi','leo trèo','thích.'],
 ['Tôi','nghĩ','bạn','Dũng','thích .'],
 ['tôi','nghĩ','anh ta','nghe','thích'],
 ['Tôi','nước','dưới','bơi','thích.'],
 ['Bạn','ngọc bích','cho tôi','xem','có thể?'],
 ['Anh','nói','về anh','tôi','nghe.'],
 ['Tôi','hi vọng','bạn','thích.'],
 ['tôi','bít tết','chín vừa','một miếng','rượu vang','một chai','gọi','muốn'],
 ['Em','cuốn','truyện tranh','mới','này','bìa sách','mua','thích'],
 // Different words with the same unsafe structure; not a blacklist of demo answers.
 ['bạn','biết','chị','nghe','muốn'],
 ['chị','rau','một phần','nước','hai chai','mua','muốn'],
 ['tôi','sách','của chị','một quyển','bút','hai chiếc','mua','muốn'],
 ['tôi','bạn','sách','đọc','muốn'],
 ['tôi','thịt','mua','không'], // Ambiguous negative vs yes/no question.
 ['bạn','áo','mặc','phải?'], // Confirmation tag, not safely an obligation modal.
 ['em','công viên','chơi','thích'],
 ['tôi','nón','một','mua','muốn'], // Missing classifier: do not invent cái.
 ['Bạn','gặp','vui.'], // Could be a greeting: do not assign the wrong experiencer.
 ['chị','gặp','buồn'], // Same unresolved adjective/predicate structure, unseen wording.
];
for(const tokens of unsafe)test(`requires review without semantic reordering: ${tokens.join('|')}`,()=>{
  const result=glossToVietnamese(tokens);assert.equal(result.method,'joined');assert.equal(result.requiresReview,true);assert.deepEqual(result.sourceTokens,tokens);
  const raw=tokens.map(t=>t.trim()).join(' ');assert.equal(result.text,/[.!?…]$/u.test(raw)?raw:raw+'.');
});

test('multiple quantity phrases are rejected even when one measure was not in the v2 list',()=>{
  const result=glossToVietnamese(['bạn','cá','một miếng','trà','một tách','gọi','muốn']);
  assert.equal(result.requiresReview,true);assert.equal(result.method,'joined');
});

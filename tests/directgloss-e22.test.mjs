import test from 'node:test';
import assert from 'node:assert/strict';
import {buildIndex,lookup} from '../web/e22/ui/match.mjs';

const index=buildIndex([
  [['lớp trưởng','ai'],'approved',['Lớp trưởng là ai?']],
  [['a'],'review',['A']],
  [['b'],'ambiguous',['B','C']],
  [['c','d','e','f'],'approved',['C D E F']],
]);

test('only a complete, approved gloss sequence enables speech',()=>{
  const match=lookup(index,['lớp trưởng','ai']);
  assert.equal(match.auto,true);
  assert.deepEqual(match.choices,['Lớp trưởng là ai?']);
  for(const words of [['lớp','trưởng','ai'],['ai','lớp trưởng'],['a'],['b'],[],['ai']]){
    assert.equal(lookup(index,words).auto,false);
  }
  assert.equal(lookup(null,['ai']).auto,false);
});
test('a near match requires review',()=>{
  const near=lookup(index,['c','d','f']);
  assert.equal(near.status,'suggested');
  assert.equal(near.auto,false);
});

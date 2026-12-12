import test from 'node:test';
import assert from 'node:assert/strict';
import { latestGate, chartSeries, bestValidation, previewIndexAt, percent } from '../app/static/core.mjs';

test('stale inspection/inference responses cannot replace a newer sample', () => {
  const gate = latestGate(), first = gate.next(), second = gate.next();
  assert.equal(gate.current(first), false); assert.equal(gate.current(second), true);
  gate.next(); assert.equal(gate.current(second), false);
});
test('missing losses remain gaps rather than fabricated zero values', () => {
  assert.deepEqual(chartSeries([{ epoch: 1, loss: null }, { epoch: 2, loss: 1.2 }], 'loss'), [{ epoch: 1, value: null }, { epoch: 2, value: 1.2 }]);
});
test('WER above 100 percent remains visible and best validation comes from actual rows', () => {
  const rows = [{ epoch: 1, val_wer: 1.3 }, { epoch: 2, val_wer: .91 }];
  assert.equal(chartSeries(rows, 'val_wer', 100)[0].value, 130);
  assert.equal(bestValidation(rows).epoch, 2); assert.equal(percent(null), '—');
});
test('skeleton playback maps original frame positions to the sampled preview', () => {
  assert.equal(previewIndexAt([0, 5, 10, 15], 9), 1); assert.equal(previewIndexAt([0, 5, 10, 15], 15), 3);
});

/** DOM/engine fixtures only: verifies wiring, not browser rendering or audible output. */
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';

class Node {
  constructor() { this.value = ''; this.textContent = ''; this.disabled = false; this.hidden = false; this.dataset = {}; this.listeners = {}; this.children = []; this.attributes = {}; this.classList = { toggle() {} }; }
  addEventListener(name, fn) { (this.listeners[name] ||= []).push(fn); }
  dispatch(name) { for (const fn of this.listeners[name] || []) fn({ target: this }); }
  replaceChildren(...values) { this.children = values; if (values[0]?.value !== undefined) this.value = values[0].value; }
  append(...values) { this.children.push(...values); }
  setAttribute(key, value) { this.attributes[key] = value; }
  removeAttribute(key) { delete this.attributes[key]; }
  scrollIntoView() {}
}

async function mount(tag, recognition = false, predictionTokens = ['TÔI', 'CẦN GIÚP ĐỠ']) {
  const html = await readFile(new URL('../app/static/index.html', import.meta.url), 'utf8');
  const nodes = new Map([...html.matchAll(/\bid="([^"]+)"/g)].map(m => [m[1], new Node()]));
  nodes.get('speechRate').value = '1';
  nodes.get('modelSelect').value = 'model1'; nodes.get('checkpointKind').value = 'best';
  const listeners = {}, requests = [], speechEvents = {}, spoken = [];
  const engine = {
    voices: [], paused: false, getVoices() { return this.voices; },
    addEventListener(name, fn) { speechEvents[name] = fn; }, removeEventListener() {},
    cancel() {}, speak(value) { spoken.push(value); },
    pause() { this.paused = true; }, resume() { this.paused = false; },
  };
  const saved = new Map(['document', 'window', 'fetch', 'speechSynthesis', 'SpeechSynthesisUtterance', 'setInterval', 'cancelAnimationFrame'].map(k => [k, Object.getOwnPropertyDescriptor(globalThis, k)]));
  globalThis.document = { getElementById: id => { assert.ok(nodes.has(id), `Unknown DOM ID: ${id}`); return nodes.get(id); }, createElement: () => new Node(), querySelectorAll: () => [], addEventListener() {} };
  globalThis.window = { addEventListener: (name, fn) => { listeners[name] = fn; } };
  globalThis.speechSynthesis = engine;
  globalThis.SpeechSynthesisUtterance = class { constructor(text) { this.text = text; } };
  globalThis.setInterval = () => 0;
  globalThis.cancelAnimationFrame = () => {};
  nodes.get('skeleton').getContext = () => ({ clearRect() {} });
  nodes.get('skeleton').getBoundingClientRect = () => ({ width: 0, height: 0 });
  globalThis.fetch = async url => {
    requests.push(url);
    const result = url.endsWith('/models') ? { items: recognition ? [{ id: 'model1', alias: 'M1', name: 'fixture', detail: '', parameters: 1, checkpoints: { best: { present: true } } }] : [] }
      : url.endsWith('/system') ? { availableRamMb: 1000, vocabularySize: 12205, splitRows: { train: 22385, validation: 2799 } }
      : recognition && url.startsWith('/api/v1/samples/inspect?') ? { sample: { filename: 'fixture.npy', frames: 1, fps: 30, validRatio: 0, warnings: [] }, preview: { frames: [[[0, 0, 0]]], frameIndices: [0] } }
      : recognition && url.startsWith('/api/v1/predictions?') ? { modelId: 'model1', decoder: 'greedy', tokens: predictionTokens, emptyPrediction: !predictionTokens.length, inferenceMs: 1, frames: 1 }
      : null;
    assert.ok(result, 'TTS must not invoke inference or send speech text');
    return { ok: true, json: async () => result };
  };
  await import(new URL(`../app/static/app.js?tts-fixture=${tag}`, import.meta.url));
  await new Promise(resolve => setImmediate(resolve));
  return {
    nodes, engine, spoken, requests, listeners,
    discover() { engine.voices = [{ name: 'Microsoft An', voiceURI: 'an', lang: 'vi-VN', localService: true }]; speechEvents.voiceschanged(); },
    restore() { for (const [key, descriptor] of saved) { if (descriptor) Object.defineProperty(globalThis, key, descriptor); else delete globalThis[key]; } },
  };
}

test('standalone TTS discovers voices late and speaks only after explicit click, without a model request', async () => {
  const ui = await mount('standalone');
  try {
    assert.equal(ui.nodes.get('speechRead').disabled, true);
    ui.discover(); ui.nodes.get('speechExample').dispatch('click');
    assert.equal(ui.spoken.length, 0);
    assert.equal(ui.nodes.get('speechRead').disabled, false);
    assert.match(ui.nodes.get('speechSource').textContent, /không phải dự đoán/);
    ui.nodes.get('speechRead').dispatch('click');
    assert.equal(ui.spoken.length, 1);
    assert.match(ui.spoken[0].text, /Xin chào/);
    ui.spoken[0].onstart();
    assert.equal(ui.nodes.get('speechRead').disabled, true);
    assert.equal(ui.nodes.get('speechStop').disabled, false);
    ui.nodes.get('speechPause').dispatch('click');
    assert.equal(ui.nodes.get('speechPause').textContent, 'Tiếp tục');
    ui.nodes.get('speechPause').dispatch('click');
    ui.spoken[0].onend();
    assert.match(ui.nodes.get('speechStatus').textContent, /đọc xong/);
    assert.equal(ui.nodes.get('speechRead').disabled, false);
    assert.equal(ui.requests.length, 2);
  } finally { ui.restore(); }
});

test('prediction glosses populate speech without autoplay and never overwrite an edited manual draft', async () => {
  const ui = await mount('prediction', true);
  const settle = () => new Promise(resolve => setImmediate(resolve));
  try {
    ui.discover(); ui.nodes.get('decoder').value = 'greedy';
    ui.nodes.get('sampleFile').files = [{ name: 'fixture.npy', size: 100 }];
    ui.nodes.get('sampleFile').dispatch('change'); await settle();
    ui.nodes.get('predict').dispatch('click'); await settle();
    assert.equal(ui.nodes.get('speechText').value, 'TÔI, CẦN GIÚP ĐỠ');
    assert.equal(ui.spoken.length, 0);
    ui.nodes.get('speak').dispatch('click');
    assert.equal(ui.spoken[0].text, 'TÔI, CẦN GIÚP ĐỠ');
    ui.nodes.get('speechText').value = 'Bản nhập tay'; ui.nodes.get('speechText').dispatch('input');
    ui.nodes.get('predict').dispatch('click'); await settle();
    assert.equal(ui.nodes.get('speechText').value, 'Bản nhập tay');
    ui.nodes.get('speechFromResult').dispatch('click');
    assert.equal(ui.nodes.get('speechText').value, 'TÔI, CẦN GIÚP ĐỠ');
  } finally { ui.restore(); }
});

test('editing and leaving the page cancel stale speech and restore usable controls', async () => {
  const ui = await mount('lifecycle');
  try {
    ui.discover(); ui.nodes.get('speechExample').dispatch('click');
    ui.nodes.get('speechRead').dispatch('click'); const old = ui.spoken[0];
    ui.nodes.get('speechText').value = 'Văn bản mới'; ui.nodes.get('speechText').dispatch('input');
    old.onend(); old.onerror({ error: 'canceled' });
    assert.match(ui.nodes.get('speechSource').textContent, /nhập tay/);
    assert.equal(ui.nodes.get('speechRead').disabled, false);
    ui.nodes.get('speechRead').dispatch('click');
    assert.equal(ui.spoken[1].text, 'Văn bản mới');
    ui.listeners.pagehide();
    assert.equal(ui.nodes.get('speechStop').disabled, true);
    assert.equal(ui.nodes.get('speechRead').disabled, false);
    assert.match(ui.nodes.get('speechStatus').textContent, /dừng/);
  } finally { ui.restore(); }
});

test('manual gloss becomes an inspectable sentence and reaches TTS only on request', async () => {
  const ui = await mount('sentence-manual');
  try {
    ui.discover();
    ui.nodes.get('sentenceGloss').value = 'TÔI | HỌC SINH';
    ui.nodes.get('sentenceGloss').dispatch('input');
    ui.nodes.get('sentenceConvert').dispatch('click');
    assert.equal(ui.nodes.get('sentenceText').textContent, 'Tôi là học sinh.');
    assert.equal(ui.nodes.get('sentenceOriginal').textContent, 'TÔI | HỌC SINH');
    assert.equal(ui.nodes.get('sentenceStatus').dataset.state, 'rule');
    assert.equal(ui.nodes.get('sentenceUse').disabled, false);
    assert.equal(ui.spoken.length, 0);
    assert.equal(ui.nodes.get('speechText').value, '');
    ui.nodes.get('sentenceUse').dispatch('click');
    assert.equal(ui.nodes.get('speechText').value, 'Tôi là học sinh.');
    assert.match(ui.nodes.get('speechSource').textContent, /Câu gợi ý/);
    assert.equal(ui.spoken.length, 0);
    ui.nodes.get('speechRead').dispatch('click');
    assert.equal(ui.spoken[0].text, 'Tôi là học sinh.');
    ui.nodes.get('sentenceGloss').value = 'BẠN | TÊN | GÌ';
    ui.nodes.get('sentenceGloss').dispatch('input');
    assert.equal(ui.nodes.get('sentenceUse').disabled, true);
    assert.equal(ui.nodes.get('sentenceOutput').hidden, true);
    assert.equal(ui.nodes.get('speechText').value, '');
    ui.spoken[0].onend();
    assert.equal(ui.nodes.get('speechStop').disabled, true);
    assert.equal(ui.requests.length, 2);
  } finally { ui.restore(); }
});

test('unknown and invalid glosses show truthful fallbacks/errors and cannot reuse stale sentences', async () => {
  const ui = await mount('sentence-fallback');
  try {
    ui.nodes.get('sentenceExample').dispatch('click');
    assert.equal(ui.nodes.get('sentenceText').textContent, 'Tôi cần giúp đỡ.');
    assert.match(ui.nodes.get('sentenceStatus').textContent, /Ví dụ nhập tay/);
    ui.nodes.get('sentenceGloss').value = '<img src=x> | ĐI | ĐI';
    ui.nodes.get('sentenceGloss').dispatch('input'); ui.nodes.get('sentenceConvert').dispatch('click');
    assert.equal(ui.nodes.get('sentenceText').textContent, '<img src=x> ĐI ĐI.');
    assert.equal(ui.nodes.get('sentenceStatus').dataset.state, 'joined');
    ui.nodes.get('sentenceUse').dispatch('click');
    assert.match(ui.nodes.get('speechSource').textContent, /Bản ghép/);
    ui.nodes.get('sentenceGloss').value = 'TÔI || ĐI';
    ui.nodes.get('sentenceGloss').dispatch('input'); ui.nodes.get('sentenceConvert').dispatch('click');
    assert.equal(ui.nodes.get('sentenceUse').disabled, true);
    assert.equal(ui.nodes.get('sentenceOutput').hidden, true);
    assert.equal(ui.nodes.get('sentenceStatus').dataset.state, 'error');
    assert.match(ui.nodes.get('sentenceStatus').textContent, /trống/);
    assert.equal(ui.spoken.length, 0);
    assert.equal(ui.requests.length, 2);
  } finally { ui.restore(); }
});

test('predictions suggest sentences independently of voices; model reset clears only derived drafts', async () => {
  const ui = await mount('sentence-prediction', true);
  const settle = () => new Promise(resolve => setImmediate(resolve));
  try {
    ui.nodes.get('decoder').value = 'greedy';
    ui.nodes.get('sampleFile').files = [{ name: 'fixture.npy', size: 100 }];
    ui.nodes.get('sampleFile').dispatch('change'); await settle();
    ui.nodes.get('predict').dispatch('click'); await settle();
    assert.equal(ui.nodes.get('sentenceText').textContent, 'Tôi cần giúp đỡ.');
    assert.equal(ui.nodes.get('sentenceFromResult').disabled, false);
    assert.equal(ui.nodes.get('createSentence').disabled, false);
    assert.equal(ui.nodes.get('speechRead').disabled, true); // No voice yet; conversion still works.
    ui.nodes.get('speechText').value = 'Bản nhập tay'; ui.nodes.get('speechText').dispatch('input');
    ui.nodes.get('sentenceGloss').value = 'BẠN | KHỎE | KHÔNG'; ui.nodes.get('sentenceGloss').dispatch('input');
    ui.nodes.get('sentenceConvert').dispatch('click');
    ui.nodes.get('predict').dispatch('click'); await settle();
    assert.equal(ui.nodes.get('sentenceText').textContent, 'Bạn có khỏe không?');
    assert.equal(ui.nodes.get('speechText').value, 'Bản nhập tay');
    ui.nodes.get('createSentence').dispatch('click');
    assert.equal(ui.nodes.get('sentenceText').textContent, 'Tôi cần giúp đỡ.');
    assert.deepEqual(ui.nodes.get('glosses').children.map(node => node.textContent), ['TÔI', 'CẦN GIÚP ĐỠ']);
    ui.nodes.get('sentenceUse').dispatch('click');
    ui.nodes.get('modelSelect').dispatch('change');
    assert.equal(ui.nodes.get('sentenceGloss').value, '');
    assert.equal(ui.nodes.get('sentenceUse').disabled, true);
    assert.equal(ui.nodes.get('speechText').value, '');
    assert.equal(ui.nodes.get('sentenceFromResult').disabled, true);
    assert.equal(ui.spoken.length, 0);
  } finally { ui.restore(); }
});

test('empty model output cannot invent a sentence or enable a result conversion', async () => {
  const ui = await mount('sentence-empty-prediction', true, []);
  const settle = () => new Promise(resolve => setImmediate(resolve));
  try {
    ui.nodes.get('sampleFile').files = [{ name: 'fixture.npy', size: 100 }];
    ui.nodes.get('sampleFile').dispatch('change'); await settle();
    ui.nodes.get('predict').dispatch('click'); await settle();
    assert.equal(ui.nodes.get('sentenceStatus').dataset.state, 'empty');
    assert.equal(ui.nodes.get('sentenceText').textContent, '');
    assert.equal(ui.nodes.get('sentenceUse').disabled, true);
    assert.equal(ui.nodes.get('createSentence').disabled, true);
    assert.equal(ui.nodes.get('sentenceFromResult').disabled, true);
    assert.equal(ui.spoken.length, 0);
  } finally { ui.restore(); }
});

test('fallback prediction remains labeled as a draft and is discarded on model change', async () => {
  const ui = await mount('sentence-unknown-prediction', true, ['<unk>', 'ĐI', 'ĐI']);
  const settle = () => new Promise(resolve => setImmediate(resolve));
  try {
    ui.nodes.get('sampleFile').files = [{ name: 'fixture.npy', size: 100 }];
    ui.nodes.get('sampleFile').dispatch('change'); await settle();
    ui.nodes.get('predict').dispatch('click'); await settle();
    assert.equal(ui.nodes.get('sentenceStatus').dataset.state, 'joined');
    ui.nodes.get('sentenceUse').dispatch('click');
    assert.equal(ui.nodes.get('speechText').value, '<unk> ĐI ĐI.');
    assert.match(ui.nodes.get('speechSource').textContent, /Bản ghép gloss dự đoán/);
    ui.nodes.get('modelSelect').dispatch('change');
    assert.equal(ui.nodes.get('speechText').value, '');
    assert.equal(ui.nodes.get('sentenceUse').disabled, true);
    assert.equal(ui.spoken.length, 0);
  } finally { ui.restore(); }
});

import test from 'node:test';
import assert from 'node:assert/strict';
import { SpeechController, localVietnameseVoices, glossSpeechText, speechChunks } from '../app/static/speech.mjs';

const vi = { name: 'Microsoft An', voiceURI: 'an', lang: 'vi-VN', localService: true };
const remote = { name: 'Online Vietnamese', voiceURI: 'online', lang: 'vi-VN', localService: false };
const english = { name: 'English', voiceURI: 'en', lang: 'en-US', localService: true };

class Utterance {
  constructor(text) { this.text = text; }
}

function fixture(voices = [vi, remote, english]) {
  let callback;
  const engine = {
    voices, spoken: [], cancelled: 0, paused: false,
    getVoices() { return this.voices; },
    addEventListener(name, handler) { assert.equal(name, 'voiceschanged'); callback = handler; },
    removeEventListener(name, handler) { if (callback === handler) callback = null; },
    speak(value) { this.spoken.push(value); },
    cancel() { this.cancelled++; },
    pause() { this.paused = true; },
    resume() { this.paused = false; },
    changed() { callback?.(); },
  };
  const states = [];
  const controller = new SpeechController({ synthesis: engine, Utterance, onChange: value => states.push(value) });
  return { engine, controller, states };
}

test('only local Vietnamese voices are offered, including vi_VN language tags', () => {
  const alternate = { ...vi, voiceURI: 'alternate', lang: 'vi_VN' };
  assert.deepEqual(localVietnameseVoices([english, remote, vi, alternate, vi]).map(v => v.voiceURI), ['an', 'alternate']);
});

test('gloss formatting keeps repetitions, accents and multiword units without inventing translation', () => {
  assert.equal(glossSpeechText(['TÔI', 'CẦN GIÚP ĐỠ', 'CẦN GIÚP ĐỠ']), 'TÔI, CẦN GIÚP ĐỠ, CẦN GIÚP ĐỠ');
  assert.equal(glossSpeechText([]), '');
  assert.throws(() => glossSpeechText(['A', null]), /gloss/i);
});

test('bounded chunks preserve text and do not split surrogate pairs', () => {
  const text = 'Xin chào. Tôi cần giúp đỡ. '.repeat(15).trim();
  const chunks = speechChunks(text);
  assert.ok(chunks.length > 1);
  assert.ok(chunks.every(x => Array.from(x).length <= 180));
  assert.equal(chunks.join(' ').replace(/\s+/gu, ' '), text.replace(/\s+/gu, ' '));
  const long = speechChunks('😀'.repeat(400));
  assert.equal(long.join(''), '😀'.repeat(400));
  assert.ok(long.every(x => !/[\uD800-\uDBFF]$/.test(x)));
});

test('late voice discovery updates readiness without automatically speaking', () => {
  const { engine, controller } = fixture([]);
  assert.equal(controller.state.phase, 'no-voice');
  engine.voices = [remote, vi]; engine.changed();
  assert.equal(controller.state.phase, 'ready');
  assert.equal(controller.state.voices.length, 1);
  assert.equal(engine.spoken.length, 0);
  controller.destroy(); engine.voices = []; engine.changed();
  assert.equal(controller.state.voices.length, 1);
});

test('unsupported API, unavailable voice and invalid input fail without speech', () => {
  const unavailable = new SpeechController({ synthesis: null, Utterance: null });
  assert.equal(unavailable.state.phase, 'unsupported');
  assert.equal(unavailable.speak('Xin chào'), false);
  const { engine, controller } = fixture();
  assert.equal(controller.speak('   '), false);
  assert.equal(controller.speak('x'.repeat(2001)), false);
  assert.equal(controller.speak('Xin chào', { rate: 9 }), false);
  assert.equal(controller.speak('Xin chào', { voiceURI: 'online' }), false);
  assert.equal(engine.spoken.length, 0);
  assert.equal(controller.speak('Xin chào', { voiceURI: 'an', rate: 1.1 }), true);
  assert.equal(engine.spoken[0].voice, vi);
  assert.equal(engine.spoken[0].rate, 1.1);
  assert.equal(engine.spoken[0].lang, 'vi-VN');
});

test('pause/resume and completion have separate states and keep the same utterance', () => {
  const { engine, controller } = fixture();
  controller.speak('Xin chào');
  const utterance = engine.spoken[0]; utterance.onstart();
  assert.equal(controller.state.phase, 'speaking');
  controller.togglePause(); assert.equal(controller.state.phase, 'paused');
  assert.equal(engine.paused, true);
  controller.togglePause(); assert.equal(controller.state.phase, 'speaking');
  assert.equal(engine.paused, false);
  assert.equal(engine.spoken.length, 1);
  utterance.onend(); assert.equal(controller.state.phase, 'finished');
});

test('stop invalidates queued callbacks and prevents the next chunk', () => {
  const { engine, controller } = fixture();
  controller.speak('Xin chào mọi người. '.repeat(30));
  const previous = engine.spoken[0]; previous.onstart();
  controller.stop(); assert.equal(controller.state.phase, 'stopped');
  previous.onend(); previous.onerror({ error: 'canceled' });
  assert.equal(engine.spoken.length, 1);
  assert.equal(controller.state.phase, 'stopped');
});

test('replacement ignores old completion/error and reads all new chunks in order', () => {
  const { engine, controller } = fixture();
  controller.speak('Câu cũ'); const old = engine.spoken[0];
  const text = 'Tôi cần giúp đỡ. '.repeat(25).trim();
  controller.speak(text); old.onend(); old.onerror({ error: 'interrupted' });
  assert.notEqual(controller.state.phase, 'error');
  for (let i = 1; i < engine.spoken.length; i++) engine.spoken[i].onend();
  assert.equal(engine.spoken.slice(1).map(x => x.text).join(' '), text);
  assert.equal(controller.state.phase, 'finished');
});

test('engine errors and synchronous failures restore controls rather than report success', () => {
  const { engine, controller } = fixture();
  controller.speak('Xin chào'); engine.spoken[0].onerror({ error: 'not-allowed' });
  assert.equal(controller.state.phase, 'error');
  assert.match(controller.state.message, /trình duyệt/i);
  engine.speak = () => { throw new Error('device failed'); };
  assert.equal(controller.speak('Thử lại'), false);
  assert.equal(controller.state.phase, 'error');
});

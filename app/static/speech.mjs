/** Local Vietnamese speech only. No network, model access or automatic playback. */
export const MAX_SPEECH_LENGTH = 2000;
const ACTIVE = new Set(['starting', 'speaking', 'paused']);

export function localVietnameseVoices(voices) {
  const seen = new Set();
  return Array.from(voices || []).filter(voice => {
    const key = voice.voiceURI || `${voice.lang}:${voice.name}`;
    if (!voice.localService || !/^vi(?:-|$)/i.test(voice.lang.replaceAll('_', '-')) || seen.has(key)) return false;
    seen.add(key); return true;
  });
}

export function glossSpeechText(tokens) {
  if (!Array.isArray(tokens) || tokens.some(t => typeof t !== 'string')) throw new TypeError('Invalid gloss tokens');
  return tokens.map(t => t.trim()).filter(Boolean).join(', ');
}

export function speechChunks(text, limit = 180) {
  const chunks = []; let current = '';
  for (const word of text.trim().split(/\s+/u).filter(Boolean)) {
    const letters = Array.from(word);
    if (letters.length > limit) {
      if (current) chunks.push(current); current = '';
      for (let i = 0; i < letters.length; i += limit) chunks.push(letters.slice(i, i + limit).join(''));
    } else if (Array.from(current).length + letters.length + (current ? 1 : 0) > limit) {
      chunks.push(current); current = word;
    } else current += (current ? ' ' : '') + word;
  }
  if (current) chunks.push(current);
  return chunks;
}

export class SpeechController {
  constructor({ synthesis = globalThis.speechSynthesis, Utterance = globalThis.SpeechSynthesisUtterance, onChange = () => {} } = {}) {
    this.synthesis = synthesis; this.Utterance = Utterance; this.onChange = onChange;
    this.generation = 0; this.utterance = null; this.chunks = []; this.index = 0;
    this.supported = Boolean(synthesis?.getVoices && Utterance);
    this.state = { phase: 'unsupported', supported: this.supported, voices: [], message: '', chunk: 0, total: 0 };
    this.voiceListener = () => this.refreshVoices();
    this.synthesis?.addEventListener?.('voiceschanged', this.voiceListener);
    this.refreshVoices();
  }

  update(phase, message, extra = {}) {
    this.state = { ...this.state, phase, message, ...extra };
    this.onChange(this.state);
  }

  refreshVoices() {
    if (!this.supported) {
      this.update('unsupported', 'Trình duyệt chưa hỗ trợ giọng đọc. Hãy thử Microsoft Edge hoặc Chrome.'); return;
    }
    let voices;
    try { voices = localVietnameseVoices(this.synthesis.getVoices()); }
    catch { voices = []; }
    if (ACTIVE.has(this.state.phase)) this.update(this.state.phase, this.state.message, { voices });
    else this.update(voices.length ? 'ready' : 'no-voice', voices.length
      ? 'Sẵn sàng. Chỉ dùng giọng Việt trên máy; không gửi văn bản lên dịch vụ TTS.'
      : 'Chưa thấy giọng Việt cục bộ. Cài giọng tiếng Việt của Windows rồi bấm Tải lại giọng hoặc mở lại trình duyệt.', { voices });
  }

  stop(silent = false) {
    // Invalidate callbacks before cancel(), which may dispatch an old error/end.
    this.generation++; this.chunks = []; this.index = 0; this.utterance = null;
    try { this.synthesis?.cancel(); } catch { /* Best effort on browser shutdown. */ }
    if (!silent) this.update('stopped', 'Đã dừng đọc.', { chunk: 0, total: 0 });
  }

  fail(message) { this.stop(true); this.update('error', message); return false; }

  speak(text, { voiceURI, rate = 1 } = {}) {
    if (!this.supported) { this.refreshVoices(); return false; }
    if (typeof text !== 'string' || !text.trim()) return this.fail('Nhập văn bản hoặc lấy gloss dự đoán trước khi đọc.');
    if (text.length > MAX_SPEECH_LENGTH) return this.fail(`Chỉ đọc tối đa ${MAX_SPEECH_LENGTH} ký tự mỗi lượt.`);
    if (!Number.isFinite(rate) || rate < .6 || rate > 1.4) return this.fail('Tốc độ đọc phải từ 0,6 đến 1,4.');
    let voices;
    try { voices = localVietnameseVoices(this.synthesis.getVoices()); }
    catch { return this.fail('Không lấy được danh sách giọng. Hãy tải lại giọng.'); }
    const voice = voiceURI ? voices.find(v => (v.voiceURI || `${v.lang}:${v.name}`) === voiceURI) : voices[0];
    if (!voice) return this.fail('Giọng Việt cục bộ đã chọn không còn sẵn sàng. Hãy tải lại giọng.');
    this.stop(true); this.chunks = speechChunks(text); this.voice = voice; this.rate = rate;
    try { if (this.synthesis.paused) this.synthesis.resume(); }
    catch { return this.fail('Không khởi động lại được giọng đọc. Hãy mở lại trình duyệt.'); }
    return this.readChunk(this.generation);
  }

  readChunk(generation) {
    if (generation !== this.generation) return false;
    if (this.index === this.chunks.length) {
      this.utterance = null; this.update('finished', 'Đã đọc xong văn bản.'); return true;
    }
    try {
      const utterance = new this.Utterance(this.chunks[this.index]);
      this.utterance = utterance; // Retain the active utterance until completion/cancel.
      utterance.voice = this.voice; utterance.lang = this.voice.lang.replaceAll('_', '-'); utterance.rate = this.rate;
      utterance.onstart = () => {
        if (generation === this.generation) this.update(this.synthesis.paused ? 'paused' : 'speaking', 'Đang đọc tiếng Việt…');
      };
      utterance.onend = () => {
        if (generation !== this.generation) return;
        this.index++; this.readChunk(generation);
      };
      utterance.onerror = event => {
        if (generation !== this.generation) return;
        this.fail(event.error === 'not-allowed'
          ? 'Trình duyệt chặn âm thanh. Bấm Đọc tiếng Việt để thử lại và kiểm tra tab có bị tắt tiếng không.'
          : 'Không phát được giọng đọc. Kiểm tra loa, tải lại giọng rồi thử lại.');
      };
      this.update(this.synthesis.paused ? 'paused' : 'starting', 'Đang chuẩn bị giọng đọc…', { chunk: this.index + 1, total: this.chunks.length });
      this.synthesis.speak(utterance); return true;
    } catch { return this.fail('Không khởi động được giọng đọc trên trình duyệt này.'); }
  }

  togglePause() {
    if (!ACTIVE.has(this.state.phase)) return;
    try {
      if (this.state.phase === 'paused') { this.synthesis.resume(); this.update('speaking', 'Đang đọc tiếng Việt…'); }
      else { this.synthesis.pause(); this.update('paused', 'Đã tạm dừng. Bấm Tiếp tục để đọc tiếp.'); }
    } catch { this.fail('Trình duyệt không thực hiện được thao tác tạm dừng/tiếp tục.'); }
  }

  destroy() { this.stop(true); this.synthesis?.removeEventListener?.('voiceschanged', this.voiceListener); }
}

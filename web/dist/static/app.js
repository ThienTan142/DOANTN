import {siteApi, downloadMetrics} from './site-api.mjs';
import { latestGate, chartSeries, bestValidation, previewIndexAt, readableError, number, percent, date } from './core.mjs';
import { SpeechController, glossSpeechText, MAX_SPEECH_LENGTH } from './speech.mjs';
import { glossToVietnamese, parseGlossInput } from './sentence.mjs?v=20261211safe4';

const $ = id => document.getElementById(id);
const state = { file: null, sample: null, preview: null, bounds: null, result: null, models: [], metrics: [], page: 1, playing: false, playbackComplete: false, previewIndex: 0, timer: 0, view: 'recognition' };
const sampleGate = latestGate(), predictionGate = latestGate(), playbackGate = latestGate(), metricsGate = latestGate(), historyGate = latestGate();
let sampleAbort, predictionAbort, statusBusy = false, speech, speechOrigin = 'manual';
let sentenceDraft = null, sentenceOrigin = 'manual';
let pendingAutoRead = null;
let systemReady;

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

const api = siteApi;

function showError(message, title = 'Chưa thể hoàn tất thao tác') {
  $('alertTitle').textContent = title; $('alertText').textContent = message; $('alert').hidden = false;
}

function clearError() { $('alert').hidden = true; }

function showView(view) {
  state.view = view;
  document.querySelectorAll('.view').forEach(node => { node.hidden = node.id !== `view-${view}`; });
  document.querySelectorAll('[data-view]').forEach(node => {
    node.classList.toggle('active', node.dataset.view === view);
    if (node.dataset.view === view) node.setAttribute('aria-current', 'page'); else node.removeAttribute('aria-current');
  });
  $('breadcrumb').textContent = { recognition: 'Nhận dạng', training: 'Huấn luyện', history: 'Lịch sử', architecture: 'Kiến trúc mô hình' }[view];
  pause();
  if (view !== 'recognition') { pendingAutoRead = null; speech?.stop(); }
  if (view === 'training') loadTraining();
  if (view === 'history') loadHistory();
}

async function refreshSystem() {
  if (statusBusy) return; statusBusy = true;
  try {
    const [system, models] = await Promise.all([api('/system'), api('/models')]);
    state.models = models.items;
    $('connectionDot').className = 'status-dot online';
    $('connectionText').textContent = 'Sẵn sàng';
    $('vocabularySize').textContent = `${number(system.vocabularySize)} gloss`;
    $('splitCounts').textContent = `${number(system.splitRows.train)} / ${number(system.splitRows.validation)}`;
    updateModel(); renderArchitecture();
  } catch (error) {
    $('connectionDot').className = 'status-dot offline'; $('connectionText').textContent = 'Lỗi tải mô hình';
    showError(error.message, 'Chưa tải được cấu hình site');
  } finally { statusBusy = false; }
}

function updateModel() {
  $('modelSelect').disabled = Boolean(predictionAbort); $('decoder').disabled = $('checkpointKind').disabled = true;
  const model = state.models.find(m => m.id === $('modelSelect').value);
  const point = model?.checkpoints[$('checkpointKind').value];
  $('modelStatus').classList.toggle('available', Boolean(point?.present));
  $('modelStatus').textContent = point?.present
    ? `Epoch ${model.selectedEpoch} · CTC Greedy · ONNX đã kiểm chứng`
    : 'Mô hình chưa sẵn sàng.';
  $('predict').hidden = Boolean(predictionAbort);
  $('predict').textContent = state.result ? 'Nhận diện lại' : 'Nhận diện';
  $('predict').disabled = !state.sample || !point?.present || Boolean(predictionAbort);
}

function resetResult() {
  pendingAutoRead = null;
  $('translation').hidden = true;
  $('translatedText').textContent = $('translationNote').textContent = '';
  if (state.sample) setPredictionState('Mẫu đã sẵn sàng', 'Bấm Nhận diện để xử lý tệp đã chọn.');
  speech?.stop(); state.result = null; $('result').hidden = true; $('predictionState').hidden = false;
  if (sentenceOrigin === 'prediction') { $('sentenceGloss').value = ''; sentenceOrigin = 'manual'; resetSentenceDraft(); }
  if (speechOrigin === 'prediction' || speechOrigin.startsWith('sentence-prediction')) { $('speechText').value = ''; speechOrigin = 'manual'; }
  renderSpeech();
}

function clearFile() {
  sampleAbort?.abort(); predictionAbort?.abort(); sampleGate.next(); predictionGate.next();
  sampleAbort = predictionAbort = null; pause();
  state.file = state.sample = state.preview = state.bounds = null; state.previewIndex = 0; state.playbackComplete = false;
  $('sampleFile').value = ''; $('fileSummary').hidden = true; $('dropzone').hidden = false;
  $('viewerEmpty').hidden = false; $('quality').hidden = true;
  $('playPause').disabled = $('frameSlider').disabled = true; $('frameCounter').textContent = '— / —';
  $('cancelPrediction').hidden = true; setPredictionState('Đang chờ tệp keypoint', 'Chuỗi ký hiệu và câu tiếng Việt sẽ hiện ở đây.');
  resetResult(); drawSkeleton(); updateModel();
}

async function inspect(file) {
  clearFile(); clearError();
  if (!file || !/\.(npy|npz)$/i.test(file.name)) return showError('Chọn tệp keypoint .npy hoặc .npz.');
  if (file.size > 24 * 1024 ** 2) return showError('Tệp vượt giới hạn 24 MiB.');
  state.file = file; const token = sampleGate.next(); sampleAbort = new AbortController();
  $('inputType').textContent = 'ĐANG ĐỌC…';
  try {
    const data = await api(`/samples/inspect?filename=${encodeURIComponent(file.name)}&sourceSplit=demo`, {
      method: 'POST', body: file, headers: { 'Content-Type': 'application/octet-stream' }, signal: sampleAbort.signal,
    });
    if (!sampleGate.current(token)) return;
    setPredictionState('Mẫu đã sẵn sàng', 'Bấm Nhận diện để xử lý tệp đã chọn.');
    state.sample = data.sample; state.preview = data.preview;
    const valid = data.preview.frames.flat().filter(p => p[2] > 0);
    state.bounds = valid.length ? {
      minX: Math.min(...valid.map(p => p[0])), maxX: Math.max(...valid.map(p => p[0])),
      minY: Math.min(...valid.map(p => p[1])), maxY: Math.max(...valid.map(p => p[1])),
    } : null;
    $('dropzone').hidden = true; $('fileSummary').hidden = false; $('viewerEmpty').hidden = true; $('quality').hidden = false;
    $('fileName').textContent = data.sample.filename;
    $('fileMeta').textContent = `${number(data.sample.frames)} khung hình · ${data.sample.fps ? `${number(data.sample.fps)} FPS nguồn` : 'Xem lại ở 15 FPS · FPS nguồn chưa biết'} · ${number(file.size / 1024 ** 2)} MiB`;
    $('coverage').textContent = percent(data.sample.validRatio); $('coverageBar').value = data.sample.validRatio;
    $('qualityNote').textContent = data.sample.warnings.join(' ');
    $('playPause').disabled = $('frameSlider').disabled = false;
    $('frameSlider').max = data.preview.frames.length - 1; $('frameSlider').value = '0';
    drawSkeleton();
    if (state.view === 'recognition' && !document.hidden) play();
  } catch (error) { if (sampleGate.current(token) && error.name !== 'AbortError') showError(error.message); }
  finally { if (sampleGate.current(token)) { sampleAbort = null; $('inputType').textContent = 'NPY / NPZ'; updateModel(); } }
  await systemReady;
  if (sampleGate.current(token) && state.sample && $('autoRecognize').checked) await predict();
}

function setPredictionState(title, text, busy = false) {
  const node = $('predictionState'); node.replaceChildren(element('span', '', 'empty-symbol'), element('strong', title), element('p', text));
  node.classList.toggle('busy', busy); node.hidden = false;
}

async function predict() {
  if (!state.file || !state.sample || predictionAbort) return;
  const selected = state.models.find(model => model.id === $('modelSelect').value);
  if (!selected?.checkpoints[$('checkpointKind').value]?.present) return showError('Chưa tải được model đã kiểm chứng. Bấm Làm mới rồi thử lại.');
  clearError(); resetResult(); const token = predictionGate.next();
  predictionAbort = new AbortController(); updateModel(); $('cancelPrediction').hidden = false;
  setPredictionState('Đang nhận diện ký hiệu', 'Lần đầu sử dụng có thể mất thêm thời gian để tải mô hình.', true);
  try {
    const params = new URLSearchParams({ filename: state.file.name, modelId: $('modelSelect').value, checkpointKind: $('checkpointKind').value, decoder: $('decoder').value, sourceSplit: 'demo' });
    const result = await api(`/predictions?${params}`, { method: 'POST', body: state.file, headers: { 'Content-Type': 'application/octet-stream' }, signal: predictionAbort.signal });
    if (!predictionGate.current(token)) return;
    state.result = result; $('predictionState').hidden = true; $('result').hidden = false;
    $('resultModel').textContent = `${state.models.find(m => m.id === result.modelId)?.alias || result.modelId} · ${result.decoder}`;
    $('glosses').replaceChildren(...result.tokens.map(t => element('span', t, 'gloss-chip')));
    $('emptyPrediction').hidden = !result.emptyPrediction;
    $('inferenceTime').textContent = `${number(result.inferenceMs)} ms`; $('resultFrames').textContent = number(result.frames);
    setSentenceInput(result.tokens, 'prediction');
    useSentence();
    $('translation').hidden = !sentenceDraft?.text;
    $('translatedText').textContent = sentenceDraft?.text || '';
    $('translationNote').textContent = sentenceDraft?.requiresReview || sentenceDraft?.method === 'joined'
      ? 'Cần kiểm tra nghĩa trước khi đọc. Chọn Chỉnh câu để xem lại.' : 'Câu gợi ý theo quy tắc, có thể cần chỉnh lại.';
    if ($('autoRead').checked && result.tokens.length && sentenceDraft?.method === 'rule' && !sentenceDraft.requiresReview) pendingAutoRead = { result, text: sentenceDraft.text };
    readAfterPlayback(); renderSpeech();
    $('resultActionStatus').textContent = result.historySaved ? 'Đã lưu kết quả vào lịch sử trên thiết bị.' : 'Chưa lưu được lịch sử. Bạn có thể lưu JSON.';
  } catch (error) {
    if (!predictionGate.current(token)) return;
    if (error.name === 'AbortError') setPredictionState('Đã hủy yêu cầu', 'Bấm Nhận diện để thử lại.');
    else { showError(error.message); setPredictionState('Chưa có kết quả', 'Kiểm tra thông báo phía trên và thử lại khi điều kiện phù hợp.'); }
  } finally {
    if (predictionGate.current(token)) { predictionAbort = null; $('cancelPrediction').hidden = true; updateModel(); }
  }
}

function pause() { playbackGate.next(); state.playing = false; cancelAnimationFrame(state.timer); $('playPause').textContent = '▶'; $('playPause').setAttribute('aria-label', 'Phát skeleton'); renderSpeech(); }

function play() {
  if (!state.preview) return;
  if (state.playing) return pause();
  if (state.previewIndex >= state.preview.frames.length - 1) state.previewIndex = 0;
  state.playing = true; state.playbackComplete = false; const token = playbackGate.next();
  $('playPause').textContent = 'Ⅱ'; $('playPause').setAttribute('aria-label', 'Dừng skeleton'); renderSpeech();
  const fps = state.sample.fps || 15, started = performance.now() - state.preview.frameIndices[state.previewIndex] * 1000 / fps;
  function tick(time) {
    if (!state.playing || !playbackGate.current(token)) return;
    const frame = (time - started) / 1000 * fps;
    state.previewIndex = previewIndexAt(state.preview.frameIndices, frame); drawSkeleton();
    if (frame >= state.sample.frames - 1) { pause(); state.playbackComplete = true; readAfterPlayback(); renderSpeech(); }
    else state.timer = requestAnimationFrame(tick);
  }
  state.timer = requestAnimationFrame(tick);
}

function readAfterPlayback() {
  if (!pendingAutoRead || !state.playbackComplete || state.playing || document.hidden || state.view !== 'recognition') return;
  const queued = pendingAutoRead; pendingAutoRead = null;
  if ($('autoRead').checked && queued.result === state.result && speechOrigin === 'sentence-prediction' && queued.text === $('speechText').value) readSpeech();
}

const handEdges = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11], [11, 12], [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [17, 18], [18, 19], [19, 20], [0, 17]];
const bodyEdges = [[43, 44], [43, 45], [45, 47], [44, 46], [46, 48], [47, 49], [47, 51], [47, 53], [48, 50], [48, 52], [48, 54]];

function drawSkeleton() {
  if (state.preview) {
    $('frameSlider').value = state.previewIndex; $('frameCounter').textContent = `${state.preview.frameIndices[state.previewIndex] + 1} / ${state.sample.frames}`;
  }
  const canvas = $('skeleton'), rect = canvas.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
  if (!rect.width) return;
  canvas.width = Math.round(rect.width * dpr); canvas.height = Math.round(rect.height * dpr);
  const ctx = canvas.getContext('2d'); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, rect.width, rect.height);
  if (!state.preview) return;
  if (!state.bounds) return;
  const { minX, maxX, minY, maxY } = state.bounds;
  const scale = Math.min((rect.width - 70) / Math.max(maxX - minX, .1), (rect.height - 70) / Math.max(maxY - minY, .1));
  const points = state.preview.frames[state.previewIndex];
  const xy = p => [rect.width / 2 + (p[0] - (minX + maxX) / 2) * scale, rect.height / 2 + (p[1] - (minY + maxY) / 2) * scale];
  function edges(lines, offset, color) {
    ctx.strokeStyle = color; ctx.lineWidth = 1.8;
    lines.forEach(([a, b]) => { const p = points[a + offset], q = points[b + offset]; if (p[2] > 0 && q[2] > 0) { ctx.beginPath(); ctx.moveTo(...xy(p)); ctx.lineTo(...xy(q)); ctx.stroke(); } });
  }
  edges(bodyEdges, 0, '#9bafff'); edges(handEdges, 0, '#49e7c6'); edges(handEdges, 21, '#ffb17d');
  points.forEach((p, i) => {
    if (!p[2] || i >= 55 && !$('showFace').checked) return;
    ctx.fillStyle = i < 21 ? '#49e7c6' : i < 42 ? '#ffb17d' : i < 55 ? '#9bafff' : '#c5ddfa';
    ctx.beginPath(); ctx.arc(...xy(p), i >= 55 ? 1.1 : i < 42 ? 2.2 : 2.8, 0, 2 * Math.PI); ctx.fill();
  });
}

function speak() {
  if (!state.result?.tokens.length) return;
  if (!$('speechText').value.trim()) { setSentenceInput(state.result.tokens, 'prediction'); useSentence(); }
  readSpeech();
  $('speechPanel').open = true;
  $('speechPanel').scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

function resetSentenceDraft() {
  pendingAutoRead = null;
  sentenceDraft = null; $('sentenceOutput').hidden = true; $('sentenceUse').disabled = true;
  $('sentenceText').textContent = $('sentenceOriginal').textContent = '';
  $('sentenceStatus').textContent = 'Nhập gloss rồi bấm Tạo câu gợi ý.';
  $('sentenceStatus').dataset.state = 'empty';
  if (speechOrigin.startsWith('sentence-')) setSpeechText('', 'manual');
}

function convertSentence() {
  resetSentenceDraft();
  try {
    sentenceDraft = glossToVietnamese(parseGlossInput($('sentenceGloss').value));
    $('sentenceText').textContent = sentenceDraft.text;
    $('sentenceOriginal').textContent = sentenceDraft.sourceTokens.join(' | ');
    $('sentenceOutput').hidden = !sentenceDraft.text; $('sentenceUse').disabled = !sentenceDraft.text;
    const source = { manual: 'Gloss nhập tay', example: 'Ví dụ nhập tay · không phải prediction', prediction: 'Gloss dự đoán' }[sentenceOrigin];
    $('sentenceStatus').textContent = `${source}. ${sentenceDraft.notice}`;
    $('sentenceStatus').dataset.state = sentenceDraft.method;
  } catch (error) {
    sentenceDraft = null; $('sentenceStatus').textContent = error.message; $('sentenceStatus').dataset.state = 'error';
  }
}

function setSentenceInput(tokens, origin) {
  $('sentenceGloss').value = tokens.join(' | '); sentenceOrigin = origin; convertSentence();
}

function sentenceFromPrediction() {
  if (!state.result?.tokens.length) return;
  setSentenceInput(state.result.tokens, 'prediction');
  $('speechPanel').open = true;
  $('speechPanel').scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

function useSentence() {
  if (!sentenceDraft?.text) return;
  const suffix = sentenceDraft.method === 'joined' ? '-joined' : '';
  setSpeechText(sentenceDraft.text, `sentence-${sentenceOrigin}${suffix}`);
}

function setSpeechText(text, origin) {
  pendingAutoRead = null;
  speech.stop(); $('speechText').value = text; speechOrigin = origin; renderSpeech();
}

function readSpeech() {
  pendingAutoRead = null;
  speech.speak($('speechText').value, { voiceURI: $('speechVoice').value, rate: Number($('speechRate').value) });
}

function renderSpeech(snapshot = speech?.state) {
  if (!snapshot) return;
  const select = $('speechVoice'), previous = select.value;
  const key = voice => voice.voiceURI || `${voice.lang}:${voice.name}`;
  const signature = JSON.stringify(snapshot.voices.map(v => [key(v), v.name]));
  if (select.dataset.voices !== signature) {
    const options = snapshot.voices.map(voice => {
      const option = element('option', `${voice.name} · ${voice.lang} · cục bộ`); option.value = key(voice); return option;
    });
    if (!options.length) { const option = element('option', 'Chưa có giọng Việt cục bộ'); option.value = ''; options.push(option); }
    select.replaceChildren(...options); select.dataset.voices = signature;
    if (snapshot.voices.some(v => key(v) === previous)) select.value = previous;
  }
  const active = ['starting', 'speaking', 'paused'].includes(snapshot.phase);
  const ready = snapshot.supported && snapshot.voices.length > 0;
  const text = $('speechText').value;
  $('speechRead').disabled = !ready || active || !text.trim() || text.length > MAX_SPEECH_LENGTH;
  $('speechPause').disabled = $('speechStop').disabled = !active;
  $('speechPause').textContent = snapshot.phase === 'paused' ? 'Tiếp tục' : 'Tạm dừng';
  $('speechPause').setAttribute('aria-pressed', String(snapshot.phase === 'paused'));
  select.disabled = !ready || active; $('speechRate').disabled = active || !snapshot.supported;
  $('speechRefresh').disabled = active || !snapshot.supported;
  $('speechFromResult').disabled = !state.result?.tokens.length;
  $('sentenceFromResult').disabled = $('createSentence').disabled = !state.result?.tokens.length;
  $('speak').disabled = !ready || active || !state.result?.tokens.length;
  $('speechCount').textContent = `${text.length} / ${MAX_SPEECH_LENGTH} ký tự`;
  $('speechRateValue').textContent = `${Number($('speechRate').value).toFixed(1).replace('.', ',')}×`;
  $('speechSource').textContent = {
    manual: 'Văn bản nhập tay', example: 'Văn bản thử · không phải dự đoán', prediction: 'Lấy từ gloss dự đoán · chưa dịch câu',
    'sentence-prediction': 'Câu từ gloss dự đoán · cần kiểm tra', 'sentence-manual': 'Câu gợi ý từ gloss nhập tay',
    'sentence-example': 'Câu gợi ý từ ví dụ · không phải dự đoán',
    'sentence-manual-joined': 'Bản ghép gloss nhập tay · cần kiểm tra',
    'sentence-prediction-joined': 'Bản ghép gloss dự đoán · cần kiểm tra',
    'sentence-example-joined': 'Bản ghép gloss ví dụ · cần kiểm tra',
  }[speechOrigin];
  const waiting = pendingAutoRead && !state.playbackComplete
    ? (state.playing ? 'Đang mô phỏng khung xương; sẽ đọc khi mô phỏng kết thúc. ' : 'Mô phỏng đang tạm dừng; bấm Phát skeleton để tiếp tục rồi đọc. ') : '';
  $('speechStatus').textContent = waiting + snapshot.message + (active && snapshot.total > 1 ? ` Phần ${snapshot.chunk}/${snapshot.total}.` : '');
  $('speechStatus').dataset.state = snapshot.phase;
  $('voiceInfo').textContent = !state.result?.tokens.length ? '' : !ready ? 'Chưa có giọng Việt trên thiết bị. Mở phần giọng đọc để kiểm tra.' : active || snapshot.phase === 'error' || waiting ? $('speechStatus').textContent : '';
}

function downloadJSON(result) {
  const url = URL.createObjectURL(new Blob([JSON.stringify(result, null, 2)], { type: 'application/json' }));
  const a = element('a'); a.href = url; a.download = `cslr-${result.id || 'result'}.json`; a.click(); setTimeout(() => URL.revokeObjectURL(url), 1000);
}

async function loadTraining() {
  const token = metricsGate.next();
  try { const value = await api('/training'); if (metricsGate.current(token)) { state.metrics = value.models; renderMetrics(); } }
  catch (error) { showError(error.message); }
}

function renderMetrics() {
  const snapshot = state.metrics.find(m => m.modelId === $('metricsModel').value), rows = snapshot?.rows || [];
  $('metricsEmpty').hidden = Boolean(rows.length); $('metricsContent').hidden = !rows.length; $('exportMetrics').disabled = !rows.length;
  $('metricsSource').textContent = rows.length ? `${snapshot.sourceLabel} · ${date(snapshot.updatedAt)} · không phải live Kaggle` : 'Chưa có dữ liệu cho mô hình này';
  if (!rows.length) return;
  const best = bestValidation(rows), last = rows.at(-1);
  $('epochsCount').textContent = last.epoch; $('bestWer').textContent = percent(best?.val_wer); $('bestEpoch').textContent = best ? `epoch ${best.epoch}` : '';
  $('lastLoss').textContent = number(last.train_loss); $('metricsUpdated').textContent = date(snapshot.updatedAt);
  $('metricsRows').replaceChildren(...[...rows].reverse().map(r => {
    const tr = element('tr'); [r.epoch, number(r.train_loss), percent(r.train_wer), percent(r.val_wer), number(r.val_ctc_loss_valid_only), `${number(r.seconds / 60)} phút`].forEach(v => tr.append(element('td', v))); return tr;
  }));
  drawChart('werChart', [chartSeries(rows, 'train_wer', 100), chartSeries(rows, 'val_wer', 100)], '%');
  drawChart('lossChart', [chartSeries(rows, 'train_loss'), chartSeries(rows, 'val_ctc_loss_valid_only')], '');
}

function drawChart(id, lines, suffix) {
  const canvas = $(id), ctx = canvas.getContext('2d'), w = canvas.width, h = canvas.height;
  ctx.clearRect(0, 0, w, h); const pad = { l: 58, r: 25, t: 26, b: 40 };
  const maxX = Math.max(1, ...lines.flat().map(p => p.epoch)), maxY = Math.max(.01, ...lines.flat().filter(p => p.value !== null).map(p => p.value)) * 1.1;
  ctx.font = '11px Segoe UI,Arial'; ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const y = pad.t + i * (h - pad.t - pad.b) / 4;
    ctx.strokeStyle = '#e1e8ee'; ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
    ctx.fillStyle = '#52647a'; ctx.textAlign = 'right'; ctx.fillText(`${number(maxY * (1 - i / 4))}${suffix}`, pad.l - 10, y + 4);
  }
  [1, Math.ceil(maxX / 2), maxX].filter((v, i, a) => a.indexOf(v) === i).forEach(v => { ctx.textAlign = 'center'; ctx.fillText(`${v}`, pad.l + (v - 1) / Math.max(1, maxX - 1) * (w - pad.l - pad.r), h - 17); });
  lines.forEach((line, index) => {
    ctx.strokeStyle = index ? '#6659c8' : '#008575'; ctx.fillStyle = ctx.strokeStyle; ctx.lineWidth = 2;
    let active = false; ctx.beginPath();
    line.forEach(p => { if (p.value === null) { active = false; return; } const x = pad.l + (p.epoch - 1) / Math.max(1, maxX - 1) * (w - pad.l - pad.r), y = pad.t + (1 - p.value / maxY) * (h - pad.t - pad.b); if (active) ctx.lineTo(x, y); else ctx.moveTo(x, y); active = true; }); ctx.stroke();
    line.filter(p => p.value !== null).forEach(p => { ctx.beginPath(); ctx.arc(pad.l + (p.epoch - 1) / Math.max(1, maxX - 1) * (w - pad.l - pad.r), pad.t + (1 - p.value / maxY) * (h - pad.t - pad.b), 2.7, 0, Math.PI * 2); ctx.fill(); });
  });
}

async function importMetrics(file) {
  if (!file) return; clearError();
  try {
    await api(`/training/${$('metricsModel').value}/imports`, { method: 'POST', body: file, headers: { 'Content-Type': 'text/csv' } });
    await loadTraining();
  } catch (error) { showError(error.message); } finally { $('metricsFile').value = ''; }
}

async function loadHistory() {
  const token = historyGate.next();
  try {
    const data = await api(`/history?page=${state.page}&pageSize=10`);
    if (!historyGate.current(token)) return;
    $('historyEmpty').hidden = Boolean(data.pagination.totalItems);
    $('historyList').replaceChildren(...data.items.map(result => {
      const row = element('article', undefined, 'history-item'), info = element('div', undefined, 'history-info');
      info.append(element('strong', `${result.modelId.replace('model', 'M')} · ${result.decoder}`), element('span', date(result.createdAt)), element('span', result.filename));
      const tokens = element('div', undefined, 'history-tokens');
      tokens.append(...(result.tokens.length ? result.tokens : ['Chuỗi rỗng']).map(t => element('span', t)));
      const save = element('button', 'Lưu JSON', 'text-button'); save.addEventListener('click', () => downloadJSON(result));
      row.append(info, tokens, save); return row;
    }));
    $('historyPage').textContent = `Trang ${state.page} · ${data.pagination.totalItems} kết quả`;
    $('previousPage').disabled = state.page <= 1; $('nextPage').disabled = state.page * 10 >= data.pagination.totalItems;
    $('clearHistory').disabled = !data.pagination.totalItems;
  } catch (error) { if (historyGate.current(token)) showError(error.message); }
}

function renderArchitecture() {
  const descriptions = { model1: 'Spatial encoder → Packed BiLSTM (2 lớp, hidden128 mỗi chiều) → CTC', model2: 'Spatial encoder → TCN đa tỉ lệ (k3/5/7) → Packed BiLSTM → CTC', model3: 'Spatial encoder → TCN đa tỉ lệ → 4 Conformer blocks → CTC' };
  $('architectureModels').replaceChildren(...state.models.map(m => {
    const row = element('article', undefined, 'architecture-row'), intro = element('div'); intro.append(element('h3', m.name), element('p', m.detail));
    row.append(element('span', m.alias, 'model-number'), intro, element('p', descriptions[m.id]), element('span', `${number(m.parameters)} tham số`, 'params')); return row;
  }));
}

document.querySelectorAll('[data-view]').forEach(node => node.addEventListener('click', () => showView(node.dataset.view)));
$('dismissAlert').addEventListener('click', clearError); $('refreshSystem').addEventListener('click', refreshSystem);
$('sampleFile').addEventListener('change', e => inspect(e.target.files[0])); $('clearFile').addEventListener('click', clearFile);
$('chooseFile').addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); $('sampleFile').click(); } });
for (const event of ['dragenter', 'dragover']) $('dropzone').addEventListener(event, e => { e.preventDefault(); $('dropzone').classList.add('drag-over'); });
for (const event of ['dragleave', 'drop']) $('dropzone').addEventListener(event, e => { e.preventDefault(); $('dropzone').classList.remove('drag-over'); });
$('dropzone').addEventListener('drop', e => inspect(e.dataTransfer.files[0]));
$('predict').addEventListener('click', predict); $('cancelPrediction').addEventListener('click', () => predictionAbort?.abort());
for (const id of ['modelSelect', 'checkpointKind', 'decoder']) $(id).addEventListener('change', () => { if (!predictionAbort) resetResult(); updateModel(); if (state.sample && !predictionAbort && $('autoRecognize').checked) predict(); });
$('autoRead').addEventListener('change', () => { if (!$('autoRead').checked) { pendingAutoRead = null; speech.stop(); renderSpeech(); } });
$('playPause').addEventListener('click', play); $('showFace').addEventListener('change', drawSkeleton);
$('frameSlider').addEventListener('input', e => { state.playbackComplete = false; pause(); state.previewIndex = Number(e.target.value); drawSkeleton(); });
$('speak').addEventListener('click', speak); $('downloadResult').addEventListener('click', () => state.result && downloadJSON(state.result));
$('createSentence').addEventListener('click', sentenceFromPrediction);
$('sentenceFromResult').addEventListener('click', sentenceFromPrediction);
$('sentenceConvert').addEventListener('click', convertSentence);
$('sentenceUse').addEventListener('click', useSentence);
$('sentenceExample').addEventListener('click', () => setSentenceInput(['TÔI', 'CẦN', 'GIÚP ĐỠ'], 'example'));
$('sentenceGloss').addEventListener('input', () => { sentenceOrigin = 'manual'; resetSentenceDraft(); });
$('copyResult').addEventListener('click', async () => { try { await navigator.clipboard.writeText(state.result?.glossText || ''); $('resultActionStatus').textContent = 'Đã sao chép chuỗi gloss.'; } catch { showError('Trình duyệt chưa cho phép sao chép. Bạn có thể lưu JSON.'); } });
$('metricsModel').addEventListener('change', renderMetrics); $('metricsFile').addEventListener('change', e => importMetrics(e.target.files[0]));
$('exportMetrics').addEventListener('click', () => { downloadMetrics($('metricsModel').value).catch(e => showError(e.message)); });
$('previousPage').addEventListener('click', () => { state.page = Math.max(1, state.page - 1); loadHistory(); });
$('nextPage').addEventListener('click', () => { state.page++; loadHistory(); });
$('clearHistory').addEventListener('click', () => $('confirmClear').showModal());
$('confirmClear').addEventListener('close', async e => { if (e.target.returnValue === 'delete') { try { await api('/history', { method: 'DELETE' }); state.page = 1; await loadHistory(); } catch (error) { showError(error.message); } } });
window.addEventListener('resize', drawSkeleton); document.addEventListener('visibilitychange', () => { if (document.hidden) pause(); });
speech = new SpeechController({ onChange: renderSpeech });
$('speechRead').addEventListener('click', readSpeech);
$('speechPause').addEventListener('click', () => speech.togglePause());
$('speechStop').addEventListener('click', () => speech.stop());
$('speechRefresh').addEventListener('click', () => speech.refreshVoices());
$('speechFromResult').addEventListener('click', () => state.result && setSpeechText(glossSpeechText(state.result.tokens), 'prediction'));
$('speechExample').addEventListener('click', () => setSpeechText('Xin chào. Đây là chức năng đọc tiếng Việt của đồ án.', 'example'));
$('speechText').addEventListener('input', () => { pendingAutoRead = null; speechOrigin = 'manual'; speech.stop(); renderSpeech(); });
for (const id of ['speechVoice', 'speechRate']) $(id).addEventListener('change', () => { speech.stop(); renderSpeech(); });
$('speechRate').addEventListener('input', () => renderSpeech());
window.addEventListener('pagehide', () => { pendingAutoRead = null; pause(); speech.stop(); });
systemReady = refreshSystem();
setInterval(() => { if (!document.hidden && !predictionAbort) refreshSystem(); }, 20000);

/** Local, bounded gloss verbalizer. Rules suggest wording, not a learned VSL translator. */
const MAX_TEXT = 2000, MAX_TOKENS = 256;
const normalize = value => value.normalize('NFC').trim().replace(/\s+/gu, ' ').toLocaleLowerCase('vi');
const capitalize = value => value.charAt(0).toLocaleUpperCase('vi') + value.slice(1);
const terminate = value => /[.!?…]$/u.test(value) ? value : `${value}.`;

const subjects = ['chúng tôi', 'chúng ta', 'tôi', 'bạn', 'anh', 'chị', 'em'];
const identities = new Set(['học sinh', 'sinh viên', 'giáo viên', 'bác sĩ', 'nhân viên']);
const predicates = new Set([
  'cần giúp đỡ', 'cần nghỉ ngơi', 'muốn uống nước', 'muốn ăn cơm',
  'muốn đi học', 'muốn đi làm', 'thích ăn cá', 'thích đọc sách',
  'đi học', 'đi làm', 'về nhà', 'ăn cơm', 'uống nước', 'đọc sách',
  'học tiếng việt', 'học ngôn ngữ ký hiệu', 'khỏe', 'mệt', 'ốm', 'bận',
]);
const fixedPhrases = new Set([
  'xin chào', 'chào bạn', 'cảm ơn', 'cảm ơn bạn', 'xin lỗi', 'tạm biệt',
  'xin hãy nói chậm lại', 'làm ơn nói chậm lại',
]);

function checkedTokens(tokens) {
  if (!Array.isArray(tokens) || tokens.some(t => typeof t !== 'string' || !t.trim() || /[|\r\n]/u.test(t))) {
    throw new TypeError('Gloss phải là các nhãn không trống; dùng dấu | hoặc xuống dòng để ngăn cách.');
  }
  if (tokens.length > MAX_TOKENS) throw new RangeError('Chỉ chuyển tối đa 256 gloss mỗi lượt.');
  if (tokens.join(' | ').length > MAX_TEXT) throw new RangeError('Chỉ chuyển tối đa 2.000 ký tự mỗi lượt.');
  return [...tokens];
}

export function parseGlossInput(value) {
  if (typeof value !== 'string') throw new TypeError('Nhập chuỗi gloss dạng văn bản.');
  if (value.length > MAX_TEXT) throw new RangeError('Chỉ chuyển tối đa 2.000 ký tự mỗi lượt.');
  if (!value.trim()) return [];
  return checkedTokens(value.trim().split(/\||\r?\n/u).map(t => t.trim()));
}

function matchRule(phrase) {
  // Match complete phrases only: never discard an unmatched tail, repetition, or marker.
  if (fixedPhrases.has(phrase)) return { text: `${capitalize(phrase)}.`, ruleId: 'fixed-phrase' };
  for (const subject of subjects) {
    if (phrase === `${subject} tên gì`) return { text: `${capitalize(phrase)}?`, ruleId: 'name-question' };
    if (phrase === `${subject} khỏe không` || phrase === `${subject} có khỏe không`) {
      return { text: `${capitalize(subject)} có khỏe không?`, ruleId: 'health-question' };
    }
  }
  let prefix = '', body = phrase;
  for (const time of ['hôm nay', 'ngày mai', 'hôm qua']) {
    if (body.startsWith(`${time} `)) { prefix = `${time} `; body = body.slice(prefix.length); break; }
  }
  for (const subject of subjects) {
    if (!body.startsWith(`${subject} `)) continue;
    const rest = body.slice(subject.length + 1);
    const identity = rest.startsWith('là ') ? rest.slice(3) : rest;
    if (identities.has(identity)) return { text: `${capitalize(`${prefix}${subject} là ${identity}`)}.`, ruleId: 'subject-identity' };
    const predicate = rest.startsWith('không ') ? rest.slice(6) : rest;
    if (predicates.has(predicate)) return { text: `${capitalize(`${prefix}${subject} ${rest}`)}.`, ruleId: 'subject-predicate' };
  }
  return null;
}

export function glossToVietnamese(tokens) {
  const sourceTokens = checkedTokens(tokens);
  if (!sourceTokens.length) return { text: '', sourceTokens, method: 'empty', ruleId: null, notice: 'Chưa có gloss để tạo câu.' };
  const matched = matchRule(normalize(sourceTokens.join(' ')));
  if (matched) return {
    ...matched, sourceTokens, method: 'rule',
    notice: 'Câu gợi ý theo quy tắc. Kiểm tra nghĩa và sửa ở ô văn bản đọc trước khi phát TTS.',
  };
  return {
    text: terminate(sourceTokens.map(t => t.trim()).join(' ')), sourceTokens, method: 'joined', ruleId: null,
    notice: 'Bản ghép nguyên gloss: chưa có quy tắc cho toàn chuỗi. Chưa xác nhận là câu tự nhiên; hãy sửa trước khi đọc.',
  };
}

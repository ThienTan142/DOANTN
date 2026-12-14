/** Local, bounded gloss verbalizer. Rules suggest wording, not a learned VSL translator. */
const MAX_TEXT = 2000, MAX_TOKENS = 256;
const normalize = value => value.normalize('NFC').trim().replace(/\s+/gu, ' ').toLocaleLowerCase('vi');
const capitalize = value => value.charAt(0).toLocaleUpperCase('vi') + value.slice(1);
const terminate = value => /[.!?…]$/u.test(value) ? value : `${value}.`;

const subjects = ['chúng tôi', 'chúng ta', 'tôi', 'bạn', 'anh', 'chị', 'em'];
const simpleSubjects = new Set(subjects);
const familySubjects = new Set(['bố', 'mẹ', 'cha', 'ông', 'bà', 'vợ', 'chồng', 'con trai', 'con gái', 'anh trai', 'chị gái', 'em trai', 'em gái'].flatMap(head => [`${head} tôi`, `${head} của tôi`]));
const whatActions = new Set(['ăn', 'uống', 'mua', 'đọc', 'xem', 'học', 'thích', 'tìm', 'chọn', 'nấu', 'cần', 'muốn', 'làm']);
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
const transitiveVerbs = new Set(['mua', 'bán', 'ăn', 'uống', 'đọc', 'xem', 'thích', 'ghét', 'gặp', 'thăm', 'tìm', 'lấy', 'mang', 'gọi', 'giúp', 'học', 'nấu', 'rửa', 'mặc', 'mở', 'đóng', 'dùng', 'chọn', 'nghe', 'chơi', 'ngắm']);
const intransitiveVerbs = new Set(['ngủ', 'nghỉ', 'nghỉ ngơi', 'đi', 'đi học', 'đi làm', 'về nhà']);
const verbs = new Set([...transitiveVerbs, ...intransitiveVerbs]);
const modals = new Set(['muốn', 'cần', 'có thể', 'phải', 'nên', 'thích']);
const negatives = new Set(['không', 'chưa', 'đừng']);
const times = new Set(['hôm nay', 'ngày mai', 'hôm qua', 'bây giờ', 'buổi sáng', 'buổi tối', 'tối nay', 'sáng nay']);
const unsafeObjectWords = new Set(['và', 'nhưng', 'nếu', 'thì', 'vì', 'đã', 'đang', 'sẽ', 'không', 'chưa', 'đừng', 'muốn', 'cần', 'phải', 'nên', 'gì', 'đâu', 'ai', 'mấy', 'nào', 'bao', 'cho', 'với', 'bằng', 'trong', 'ngoài', 'dưới', 'trên', 'để', 'từ']);
const unsupportedPredicates = ['biết', 'nghĩ', 'hi vọng', 'hy vọng', 'nói', 'hỏi', 'nhìn', 'trông', 'sống', 'làm', 'chuẩn bị', 'bơi', 'bay', 'ngồi', 'trồng cây', 'truy cập', 'đến', 'quay lại', 'cố gắng', 'vẽ', 'trang trí', 'nhận', 'đăng tin', 'tốt nghiệp', 'bỏ qua', 'leo', 'đính hôn', 'pha'];
const identifiers = new Set(['lớp', 'phòng', 'tầng', 'quận', 'phường', 'số', 'mã', 'cỡ', 'size', 'chuyến']);
const classifiers = new Set(['cái', 'con', 'chiếc', 'cuốn', 'quyển', 'đôi', 'bộ', 'bát', 'đĩa', 'chai', 'tách', 'ly', 'cốc', 'miếng', 'món', 'loại', 'môn', 'ngành']);
const modifiers = new Set(['này', 'đó', 'kia', 'mới', 'cũ', 'màu xanh', 'màu trắng', 'màu đen', 'màu đỏ', 'màu vàng', 'xanh', 'trắng', 'đen', 'đỏ', 'vàng', 'xinh đẹp', 'cao', 'thấp', 'dễ thương', 'lớn', 'nhỏ', 'lớn hơn', 'nhỏ hơn', 'quốc tế', 'địa phương', 'siêu anh hùng', 'chín vừa']);
const pronouns = new Set([...subjects, 'nó', 'họ', 'anh ta', 'cô ấy', 'anh ấy', 'cô', 'chú', 'chúng nó']);
const playObjects = new Set(['cờ', 'cờ vua', 'cờ tướng', 'bóng đá', 'bóng rổ', 'bóng chuyền', 'bóng bàn', 'cầu lông', 'quần vợt', 'tennis', 'golf', 'violin', 'piano', 'đàn piano', 'đàn guitar', 'trò chơi']);
const emotionalPredicates = new Set(['vui', 'vui vẻ', 'buồn', 'hạnh phúc']);
const plainNumber = /^(?:\d+|một|hai|ba|bốn|năm|sáu|bảy|tám|chín|mười)$/u;
const quantity = /^(?:\d+|một|hai|ba|bốn|năm|sáu|bảy|tám|chín|mười|vài|ít|nhiều)(?: (?:ít|số|cái|con|chiếc|quyển|cuốn|ly|cốc|tách|chai|bát|đĩa|miếng|món|phần|ký|cân|kg|gam|lít))?$/u;

function hasUnsupportedPredicate(key) {
  return unsupportedPredicates.some(predicate => (` ${key} `).includes(` ${predicate} `));
}

function takePrefix(tokens, dictionary) {
  for (const count of [2, 1]) {
    const key = tokens.slice(0, count).map(t => t.key).join(' ');
    if (tokens.length >= count && dictionary.has(key)) { tokens.splice(0, count); return key; }
  }
  return '';
}

function takeSubject(tokens) {
  for (const count of [4, 3, 2, 1]) {
    if (tokens.length < count) continue;
    const text = tokens.slice(0, count).map(t => t.key).join(' ');
    if (familySubjects.has(text)) { tokens.splice(0, count); return { text, family: true }; }
  }
  const text = takePrefix(tokens, simpleSubjects);
  return text ? { text, family: false } : null;
}

function matchWhatQuestion(input, questionMarked) {
  if (!questionMarked) return null;
  const tokens = input.map(text => ({ text, key: normalize(text) }));
  const subject = takePrefix(tokens, simpleSubjects);
  if (!subject || tokens.length !== 2) return null;
  const action = tokens[0].key === 'gì' ? tokens[1].key : tokens[1].key === 'gì' ? tokens[0].key : '';
  if (!whatActions.has(action)) return null;
  return { text: `${capitalize(subject)} ${action} gì?`, ruleId: 'single-action-what-question-v4' };
}

function matchExplicitLocation(input) {
  const tokens = input.map(text => ({ text, key: normalize(text) }));
  const subject = takePrefix(tokens, simpleSubjects);
  if (!subject || tokens.length < 2 || tokens.length > 3) return null;
  const place = tokens[0].key === 'ở' ? tokens.slice(1) : tokens.at(-1).key === 'ở' ? tokens.slice(0, -1) : [];
  const key = place.map(t => t.key).join(' ');
  // These location heads have train-text evidence. Time, people/professions,
  // unknown place heads and movement verbs remain outside this rule.
  if (key !== 'bưu điện' && !/^phòng \d+[\p{L}]?$/u.test(key)) return null;
  return { text: `${capitalize(subject)} ở ${place.map(t => t.text).join(' ')}.`, ruleId: 'explicit-location-v4' };
}

function orderObject(tokens) {
  if (!tokens.length) return '';
  if (tokens.some(t => !/^[\p{L}\p{N}][\p{L}\p{N}\p{M}\s'-]*$/u.test(t.text) || hasUnsupportedPredicate(t.key) || t.key.split(' ').some(word => unsafeObjectWords.has(word) || verbs.has(word)))) return null;
  // A number naming an entity is not a quantity: lớp 12, phòng 204, mã 7.
  if (identifiers.has(tokens[0]?.key) && tokens.length === 2 && /^\d+[\p{L}]?$/u.test(tokens[1].key)) return tokens.map(t => t.text).join(' ');
  // Count every quantity phrase before attaching one to a noun. Never flatten
  // two requested items into a single NP (e.g. steak + one bottle of wine).
  let quantities = 0;
  for (let i = 0; i < tokens.length;) {
    if (i + 1 < tokens.length && quantity.test(`${tokens[i].key} ${tokens[i + 1].key}`)) { quantities++; i += 2; }
    else { if (quantity.test(tokens[i].key)) quantities++; i++; }
  }
  if (quantities > 1) return null;
  const countAt = side => [2, 1].find(n => tokens.length >= n && quantity.test((side === 'front' ? tokens.slice(0, n) : tokens.slice(-n)).map(t => t.key).join(' '))) || 0;
  const prefix = countAt('front'), suffix = countAt('back');
  if (prefix && suffix) return null; // Multiple quantities or no noun: ambiguous.
  const count = prefix || suffix;
  const noun = prefix ? tokens.slice(count) : suffix ? tokens.slice(0, -count) : tokens;
  if (!noun.length || noun.some(t => quantity.test(t.key))) return null;
  // Only one head plus understood modifiers/one possessive is supported.
  // Unknown words are not assumed to be adjectives, verbs or another clause.
  let head = 1;
  if (classifiers.has(noun[0].key) && noun.length > 1) head = 2;
  if (noun.length > 1 && pronouns.has(noun[0].key)) return null;
  let possessive = false;
  for (let i = head; i < noun.length; i++) {
    if (modifiers.has(noun[i].key)) continue;
    if (!possessive && noun[i].key.startsWith('của ') && i === noun.length - 1) { possessive = true; continue; }
    return null;
  }
  const amount = prefix ? tokens.slice(0, count) : suffix ? tokens.slice(-count) : [];
  if (amount.length === 1 && plainNumber.test(amount[0].key) && !classifiers.has(noun[0].key.split(' ')[0]) && !/^(?:người|cô|chàng|đứa|ông|bà) /u.test(noun[0].key)) return null;
  return [...amount, ...noun].map(t => t.text).join(' ');
}

function matchWordOrder(input) {
  const tokens = input.map(text => ({ text, key: normalize(text) }));
  const time = takePrefix(tokens, times), subject = takeSubject(tokens);
  if (!subject || !tokens.length || tokens.length > 12 || tokens.some(t => hasUnsupportedPredicate(t.key))) return null;
  let negativeBefore = '', negativeAfter = '', modal = '', modalPosition = '';
  if (negatives.has(tokens[0]?.key)) negativeBefore = tokens.shift().key;
  if (modals.has(tokens[0]?.key) && tokens.slice(1).some(t => verbs.has(t.key))) {
    modal = tokens.shift().key; modalPosition = 'front';
  } else if (modals.has(tokens.at(-1)?.key) && tokens.slice(0, -1).some(t => verbs.has(t.key))) {
    modal = tokens.pop().key; modalPosition = 'back';
  }
  // Do not guess the scope of negation around a moved modal.
  if (negativeBefore && modalPosition === 'back') return null;
  if (modalPosition === 'front' && negatives.has(tokens[0]?.key)) negativeAfter = tokens.shift().key;
  const positions = tokens.flatMap((t, i) => verbs.has(t.key) ? [i] : []);
  if (positions.length !== 1) return null;
  const at = positions[0], verb = tokens[at].key;
  if (at !== 0 && at !== tokens.length - 1) return null;
  const object = orderObject(tokens.filter((_, i) => i !== at));
  if (object === null || (object && !transitiveVerbs.has(verb))) return null;
  if (!object && transitiveVerbs.has(verb)) return null;
  if (verb === 'chơi' && !playObjects.has(normalize(object))) return null;
  if (verb === 'gặp' && emotionalPredicates.has(normalize(object))) return null;
  return { text: terminate(capitalize([time, subject.text, negativeBefore, modal, negativeAfter, verb, object].filter(Boolean).join(' '))), ruleId: subject.family ? 'family-subject-clause-v4' : 'single-clause-word-order-v3-safe' };
}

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
    for (const recipient of subjects) {
      if (phrase === `${subject} giúp ${recipient} gì`) return { text: `${capitalize(subject)} giúp gì cho ${recipient}?`, ruleId: 'help-question' };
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
  if (!sourceTokens.length) return { text: '', sourceTokens, method: 'empty', ruleId: null, requiresReview: false, notice: 'Chưa có gloss để tạo câu.' };
  const clean = sourceTokens.map((token, i) => (i === sourceTokens.length - 1 ? token.trim().replace(/[.!?…]+\s*$/u, '').trim() : token.trim()).normalize('NFC').replace(/\s+/gu, ' '));
  const keys = clean.map(normalize);
  const safe = clean.every(t => t && !/[.!?…<>#\[\]{}]/u.test(t)) && new Set(keys).size === keys.length;
  const questionMarked = /\?\s*$/u.test(sourceTokens.at(-1));
  let matched = safe ? matchRule(normalize(clean.join(' '))) || matchWhatQuestion(clean, questionMarked) || matchExplicitLocation(clean) || matchWordOrder(clean) : null;
  if (/\?\s*$/u.test(sourceTokens.at(-1)) && keys.at(-1) === 'phải') matched = null;
  if (matched && /[?!]\s*$/u.test(sourceTokens.at(-1))) matched = { ...matched, text: matched.text.replace(/[.!?…]+$/u, sourceTokens.at(-1).trim().at(-1)) };
  if (matched) return {
    ...matched, sourceTokens, method: 'rule', requiresReview: false,
    notice: 'Câu gợi ý theo quy tắc chung. Đối chiếu gloss gốc; bạn có thể sửa câu và đọc lại.',
  };
  return {
    text: terminate(sourceTokens.map(t => t.trim()).join(' ')), sourceTokens, method: 'joined', ruleId: null, requiresReview: true,
    notice: 'Bản ghép nguyên gloss: chưa có quy tắc đủ rõ cho toàn chuỗi. Cần kiểm tra và sửa; không tự đọc bản ghép chưa xác minh.',
  };
}

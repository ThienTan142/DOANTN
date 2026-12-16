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
// Grammar for unverified predictions. No dictionary, clip IDs or reference sentences.
const calendar = new Map([
  ['năm', new Set(['quý','tháng','tuần','ngày','mùa'])],
  ['quý', new Set(['tháng','tuần','ngày'])],
  ['tháng', new Set(['tuần','ngày'])],
  ['tuần', new Set(['ngày','giờ'])],
  ['ngày', new Set(['giờ','phút','giây'])],
  ['giờ', new Set(['phút','giây'])],
  ['phút', new Set(['giây'])],
]);
const cardinal = /^(?:[1-9]\d{0,3}|một|hai|ba|bốn|năm|sáu|bảy|tám|chín|mười)$/u;
const scopeNouns = new Set(['nhà','gia đình','lớp','phòng','trường','vườn','túi','thành phố','công ty','đồng hồ']);
const countNouns = new Set(['người','anh chị em','con','bạn','học sinh','sinh viên','lớp','phòng','cửa','tầng','màu','loại','môn','ngày','tuần','tháng','năm','giờ','phút','giây','mùa']);
const possession = /^(?:của )?(?:tôi|bạn|anh|chị|em|họ|chúng ta|chúng tôi)$/u;
const howActions = new Set(['ăn','uống','làm','học','đi','nấu','dùng','sử dụng','chơi']);
const describe = (text,ruleId)=>({text:capitalize(text),ruleId});
function holder(parts) {
  if(parts.length===1 && (pronouns.has(parts[0]) || scopeNouns.has(parts[0]) || /^(?:cái|vật|nhà|lớp|phòng|trường) (?:này|đó|kia)$/u.test(parts[0])))return parts[0];
  if(scopeNouns.has(parts[0]) && possession.test(parts.slice(1).join(' ')))return parts.join(' ');
  return '';
}

function naturalPattern(words,questionMarked) {
  const last=words.at(-1);
  const phrase=words.join(' ');
  const question=/^(\S+) (năm|quý|tháng|tuần|ngày|giờ|phút) (?:có )?(mùa|quý|tháng|tuần|ngày|giờ|phút|giây) (mấy|bao nhiêu)$/u.exec(phrase);
  if(question){
    const [,amount,unit,part,ask]=question;
    if(amount && cardinal.test(amount) && calendar.get(unit)?.has(part)){
      return describe((amount==='1'?'một':amount)+' '+unit+' có '+ask+' '+part+'?', 'period-count');
    }
  }
  if(last==='mấy' || last==='bao nhiêu'){
    const subject=holder(words.slice(0,-2)),noun=words.at(-2);
    if(subject && noun==='tuổi' && pronouns.has(subject))return describe(subject+' '+last+' tuổi?', 'age');
    if(noun==='giờ' && last==='mấy'){
      const topic=words.slice(0,-2).join(' ');
      if(topic==='bây giờ' || topic.startsWith('đồng hồ của ') && subject)return describe(topic+' là mấy giờ?', 'clock');
    }
    if(subject && noun!=='tuổi' && countNouns.has(noun))return describe(subject+' có '+last+' '+noun+'?', 'holder-count');
  }
  if(last==='có không' || words.slice(-2).join(' ')==='có không'){
    const rest=words.slice(0,last==='có không'?-1:-2);
    const subject=holder(rest.slice(0,-1)),predicate=rest.at(-1);
    // A place after a pronoun may express location, possession or intention.
    if(pronouns.has(subject) && (scopeNouns.has(predicate) || /^(ở|đến|về) /u.test(predicate)))return null;
    if(subject && predicate && !pronouns.has(predicate) && !verbs.has(predicate) &&
       !modals.has(predicate) && !/^(?:có|là)(?: |$)/u.test(predicate) &&
       /^[\p{L}]+(?: [\p{L}]+){0,3}$/u.test(predicate) &&
       !predicate.split(' ').some(w=>unsafeObjectWords.has(w)||negatives.has(w))){
      return describe(subject+' có '+predicate+' không?', 'polar-question');
    }
  }
  const suffix=last==='thích nhất'?1:words.slice(-2).join(' ')==='thích nhất'?2:0;
  if(suffix && simpleSubjects.has(words[0]) && !questionMarked){
    const object=words.slice(1,-suffix);
    if(object.length===1 || (object.length===2 && (classifiers.has(object[0]) || object[0]==='mùa'))){
      const noun=orderObject([{text:object.join(' '),key:object.join(' ')}]);
      if(noun && !pronouns.has(noun) && !negatives.has(noun) && !times.has(noun) && !/^(?:là|có|nhất|nào|ít|cũng)(?: |$)/u.test(noun)){
        return describe(words[0]+' thích '+noun+' nhất.', 'favorite');
      }
    }
  }
  if(words.length===3 && (last==='thế nào'||last==='như thế nào') && howActions.has(words[1]) &&
     (times.has(words[0]) || pronouns.has(words[0]) || (['ăn','uống'].includes(words[1]) && orderObject([{text:words[0],key:words[0]}])))){
    return describe(words[0]+' '+words[1]+' '+last+'?', 'how-action');
  }
  return null;
}

export function withoutDictionary(tokens){
  const sourceTokens=checkedTokens(tokens);
  if(!sourceTokens.length)return {text:'',ruleId:null};
  const clean=sourceTokens.map((s,i)=>normalize(i===tokens.length-1?s.replace(/\s*[.?!]\s*$/u,''):s));
  const safe=clean.every(s=>s && !/[.!?…<>#\[\]{}]/u.test(s)) && new Set(clean).size===clean.length;
  const pattern=safe && naturalPattern(clean,/\?\s*$/u.test(tokens.at(-1)));
  if(pattern)return pattern;
  const fallback=glossToVietnamese(tokens);
  // The literal gloss is visible separately. Do not pass an unparsed string to speech.
  return fallback.method==='rule'?{text:fallback.text,ruleId:fallback.ruleId}:{text:'',ruleId:null};
}
// These are proposals for the user to confirm. They do not replace CTC tokens.
const conversions = {
  năm:{quý:4,tháng:12}, quý:{tháng:3}, tuần:{ngày:7,giờ:168},
  ngày:{giờ:24,phút:1440,giây:86400}, giờ:{phút:60,giây:3600}, phút:{giây:60}
};
const seasonName=/^(?:mùa )?(xuân|hạ|hè|thu|đông|mưa|khô)$/u;
const numValues=['','một','hai','ba','bốn','năm','sáu','bảy','tám','chín','mười'];
const amountOf=s=>/^[1-9]\d{0,3}$/u.test(s)?Number(s):numValues.indexOf(s);
const review=(rule,text,reason)=>({rule,text,reason});

function timeRepair(w,vocab){
  const str=w.join(' ');
  // Only fixed conversions, never variable calendar lengths or an arbitrary number.
  const count=/^(\S+) (năm|quý|tuần|ngày|giờ|phút) (quý|tháng|ngày|giờ|phút|giây) (\d{1,8})$/u.exec(str);
  if(count){
    const [,raw,unit,part,observed]=count;
    const n=amountOf(raw),ratio=conversions[unit]?.[part];
    if(n<1 || !ratio)return null;
    const value=String(n*ratio);
    // For a mismatch require exactly one omitted digit, retaining all observed digits.
    if(observed!==value && (value.length!==observed.length+1 ||
       ![...value].some((_,i)=>value.slice(0,i)+value.slice(i+1)===observed)))return null;
    const reason=value===observed?'Đã kiểm tra theo quy đổi đơn vị.':
      'Mô hình nhận '+observed+' '+part+'. Giá trị '+value+' là phép quy đổi, cần bạn xác nhận.';
    return review('fixed-duration',capitalize(n===1?'một':raw)+' '+unit+' có '+value+' '+part+'.',reason);
  }
  return null;
}

function regionQuestion(w){
  if(w.length!==4 || w[0]!=='việt nam' || !['mùa','tỉnh','thành phố'].includes(w[2])
     || !['mấy','bao nhiêu'].includes(w[3]))return null;
  const region=w[1].replace(/^miền /u,'');
  const names=['nam','bắc','trung'];
  const exact=names.includes(region);
  // Short corrupted regions require a matching ending, never choose from ties.
  if(!exact && !/^[bcđdghklmnpqrstvx]\p{L}{2,4}$/u.test(region))return null;
  const candidates=names.filter(name=>name.length===region.length && region.slice(1)===name.slice(1));
  if(candidates.length!==1)return null;
  const place='miền '+capitalize(candidates[0]);
  return review('region-count','Ở '+place+' Việt Nam có '+w[3]+' '+w[2]+'?',
    exact?'Kiểm tra tên vùng trước khi đọc.':'Tên vùng “'+w[1]+'” chưa rõ. Bạn có muốn nói đến '+place+' không?');
}

function seasonList(w){
  if(!/^(?:1|một) năm /u.test(w.join(' ')))return null;
  // Keep multi-word gloss boundaries. Never invent a missing season or total.
  const grouped=/^(1|một) năm$/u.test(w[0]);
  if(!grouped && w[1]!=='năm')return null;
  const items=w.slice(grouped?1:2);
  if(items[0]==='có')items.shift();
  let count=null;
  if(items[0]==='mùa' && amountOf(items[1])>0){items.shift();count=amountOf(items.shift())}
  if(items.length<2 || items.length>6)return null;
  const seasons=[];
  let repeated=false;
  for(const item of items){
    const name=seasonName.exec(item)?.[1];
    if(!name)return null;
    if(name===seasons.at(-1)){repeated=true;continue}
    if(seasons.includes(name))return null;
    seasons.push(name);
  }
  if(seasons.length<2 || (count!==null && count!==seasons.length) ||
     (seasons.includes('hè')&&seasons.includes('hạ')))return null;
  const list=seasons.map(s=>'mùa '+s);
  const prefix=count===null?'Trong năm có ':'Một năm có '+count+' mùa, gồm ';
  return review('season-list',prefix+list.slice(0,-1).join(', ')+' và '+list.at(-1)+'.',
    (repeated?'Đã gộp tên mùa lặp liền nhau. ':'')+'Chỉ liệt kê các mùa nhận được, có thể còn thiếu.');
}

export function proposeRepair(tokens,vocab=[]){
  if(!tokens.length || tokens.length>12)return null;
  const words=tokens.map(normalize);
  const final=words.at(-1);
  if(/\?$/.test(final) && !/(?:mấy|bao nhiêu)\?$/u.test(final))return null;
  words[words.length-1]=final.replace(/\s*[.?]$/u,'');
  if(words.some(w=>!w||/[.?!<>]/u.test(w)))return null;
  return timeRepair(words,vocab) || regionQuestion(words) || seasonList(words);
}

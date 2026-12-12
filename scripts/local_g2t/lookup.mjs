import {glossToVietnamese} from './sentence.mjs?v=20261211safe4';
import rows from './train-index.mjs?v=ambiguity1';

const key = tokens => JSON.stringify(tokens.map(t => t.trim().normalize('NFC')));
const entries = new Map(rows.map(([tokens,status,choices,resolution])=>[key(tokens),{status,choices,resolution}]));
if (entries.size!==9515 || rows.length!==entries.size) throw new Error('Danh mục gloss train không hợp lệ.');
export function canAutoRead(draft) {
  return Boolean(draft?.text && !draft.requiresReview && ['original','rule'].includes(draft.method));
}
export function sentenceForResult(tokens,origin='prediction') {
  const hit = origin==='example' ? null : entries.get(key(tokens));
  if (!hit) return glossToVietnamese(tokens);
  const {status,choices}=hit;
  const base={sourceTokens:[...tokens],requiresReview:true,method:status,text:'',choices};
  if(status==='ambiguous'){
    const {resolution}=hit;
    if (resolution && ['frequent','neutral'].includes(resolution.action) &&
        choices.includes(resolution.selected)) {
      return {...base,resolution,method:'original',text:resolution.selected,
        requiresReview:false,notice:resolution.note};
    }
    return {...base,resolution,notice:resolution?.note || 'Hãy chọn câu phù hợp trước khi đọc.'};
  }
  if(status==='held') return {...base,notice:'Cặp nhãn này có lỗi văn bản đã xác nhận. Hãy kiểm tra và nhập câu thủ công.'};
  if(!['unique','review'].includes(status)||choices.length!==1) throw new Error('Bản ghi tra cứu không hợp lệ.');
  const review=status==='review';
  return {...base,method:'original',text:choices[0],requiresReview:review,
    notice:review?'Câu gốc cần đối chiếu ngữ cảnh. Hãy kiểm tra trước khi đọc.':'Câu gốc từ tập huấn luyện, khớp toàn bộ chuỗi gloss.'};
}

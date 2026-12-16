// Retrieve by the complete sequence of predicted glosses. No sample identifiers.
const key = words => JSON.stringify(words);
const numbers = words => words.join(' ').match(/\d+/gu) || [];
const negatives = words => words.join(' ').toLowerCase().match(/(?<!\p{L})(không|chưa|chẳng|đừng|chả|cấm)(?!\p{L})/gu) || [];

function distance(a,b) {
  let row = Array.from({length:b.length+1},(_,i)=>i);
  for(let i=0;i<a.length;i++){
    let diag=row[0]; row[0]=i+1;
    for(let j=1;j<=b.length;j++){
      const top=row[j];
      row[j]=Math.min(row[j-1]+1,top+1,diag+Number(a[i]!==b[j-1]));
      diag=top;
    }
  }
  return row[b.length];
}
const similarity=(a,b)=>1-distance(a,b)/Math.max(a.length,b.length,1);

export function fromIds(entries,vocab){
  if(entries.length!==9222)throw Error('Bảng câu E22 không đầy đủ.');
  const index=buildIndex(entries.map(([seq,status,choices])=>{
    if(!seq.length||!['review','approved','ambiguous'].includes(status)||
       !choices.length||choices.some(s=>typeof s!=='string'||!s.trim())||
       (status==='ambiguous')!==(choices.length>1))throw Error('Trạng thái câu không hợp lệ.');
    return [seq.map(id=>{
      if(!Number.isInteger(id)||id<1||id>vocab.length)throw Error('Sai mã gloss trong bảng câu.');
      return vocab[id-1];
    }),status,choices];
  }));
  if(index.exact.size!==entries.length)throw Error('Trùng khóa tra câu.');
  return index;
}
export function buildIndex(rows){
  const exact=new Map(),lexicon=new Set(),buckets=new Map();
  for(const [words,status,choices] of rows){
    const item={words,status,choices};
    exact.set(key(words),item);
    for(const word of words)lexicon.add(word);
    if(!buckets.has(words.length))buckets.set(words.length,[]);
    buckets.get(words.length).push(item);
  }
  return {exact,lexicon,buckets};
}
export function lookup(index,words,vocab=[]){
  const none={status:'unmatched',choices:[],auto:false};
  if(!words.length || words.some(w=>!w || /[<>]/.test(w)))return {...none,status:'invalid'};
  if(!index)return {...none,status:'unavailable'};
  const found=index.exact.get(key(words));
  if(found)return {...found,auto:found.status==='approved' && found.choices.length===1};
  if(words.length<3 || words.length>32 || words.join('').length>240)return none;
  const known=new Set(words),candidates=[];
  const maxEdits=words.length>=7?2:1;
  const q=words.join('|'),neg=key(negatives(words)),num=key(numbers(words));
  for(let n=Math.max(3,words.length-maxEdits);n<=words.length+maxEdits;n++){
    for(const item of index.buckets.get(n)||[]){
      const t=item.words;
      if(item.status!=='approved'||item.choices.length!==1)continue;
      const shared=new Set(t.filter(token=>known.has(token))).size;
      if(!shared || key(negatives(t))!==neg)continue;
      const edits=distance(words,t);
      const close=shared>=2 && edits<=maxEdits;
      if(!close)continue;
      // Prefer an ordered match retaining every predicted gloss over a replacement.
      const preservesAll = n>words.length && edits===n-words.length;
      const score=(preservesAll ? .10 : 0)+.65*(1-edits/Math.max(n,words.length))+.35*similarity(q,t.join('|'));
      if(score<.65)continue;
      candidates.push({text:item.choices[0],words:t,score,numberChange:num!==key(numbers(t))});
    }
  }
  candidates.sort((a,b)=>b.score-a.score);
  if(!candidates.length)return none;
  const top=candidates[0], unique=new Map();
  for(const c of candidates){
    if(top.score-c.score<=.09 && !unique.has(c.text))unique.set(c.text,c);
  }
  // Many equally plausible alternatives are insufficient evidence.
  if(unique.size>3)return none;
  return {status:'suggested',choices:[],suggestions:[...unique.values()],auto:false};
}

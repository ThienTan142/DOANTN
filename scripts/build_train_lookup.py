"""Generate local train-only lookup and stage UI. No test, validation or model loading."""
import csv, json, sys, shutil, os
from pathlib import Path
from collections import Counter, defaultdict
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.ambiguity_policy import resolve, write_report
from scripts.prepare_gloss_to_text_data import file_hash, normalized, require_memory_floor, tokenize_gloss
BASE=ROOT/'.state/sites/doantn-demo-20261210/dist'
if not BASE.exists(): BASE=ROOT/'web/dist'
STAGE=ROOT/'.state/web/train_lookup_stage'
LOCAL=ROOT/'.state/web/local_m3_original_v1/dist'
REPORT=ROOT/'reports/local_train_lookup'
def check(value,msg):
    if not value: raise ValueError(msg)
def read(p): return json.loads(p.read_text('utf8'))
def build_index(review=None):
    require_memory_floor()
    cfg=read(ROOT/'configs/gloss_to_text_current.json')
    folder=ROOT/cfg['data_directory']
    manifest=folder/cfg['completion_manifest']
    check(file_hash(manifest)==cfg['completion_manifest_sha256'],'Changed review metadata')
    qc=read(manifest)
    train=ROOT/'data/splits/train.csv'
    pairs=folder/'train_pairs_all.jsonl'
    check(file_hash(train)==qc['source_hashes']['train'],'Changed train source')
    check(file_hash(pairs)==qc['artifacts'][pairs.name]['sha256'],'Changed pair file')
    index=defaultdict(Counter)
    with train.open(encoding='utf-8-sig',newline='') as f:
        for i,row in enumerate(csv.DictReader(f)):
            if i%500==0: require_memory_floor()
            k=tuple(tokenize_gloss(row['Sign_sentence']))
            target=normalized(row['Sentence'])
            check(target and len(target)<=2000 and '\ufffd' not in target and len(k)<=256,'Invalid sentence')
            index[k][target]+=1
    flags={}
    with pairs.open(encoding='utf8') as f:
        for i,line in enumerate(f):
            if i%500==0: require_memory_floor()
            r=json.loads(line)
            k,y=tuple(r['input_glosses']),r['target_vi']
            q=r['quality_review']
            check(r['split']=='train' and r['target_source_field']=='Sentence' and (k,y) not in flags,'Unexpected data')
            check(k in index and index[k][y]==r['source_count'] and q['source_link']=='MATCH_PINNED_ORIGINAL_METADATA_AND_VOCABULARY','Mismatch with source')
            disposition=q['disposition']
            if disposition=='HOLD_CONFIRMED_TEXT_ISSUE': state='held'
            elif disposition=='TEXT_REVIEWED_SIGN_CONTEXT_REQUIRED':
                # Some earlier checks case-folded glosses. Only an otherwise unique literal match can clear this flag.
                unresolved=set(r.get('pending_text_review_v3',{}).get('unresolved_flags',[]))
                state='unique' if unresolved=={'multiple_target_references'} and len(index[k])==1 else 'review'
            else:
                check(disposition in ('NO_AUTOMATED_FLAGS_NOT_CERTIFIED','TEXT_ALARMS_EXPLAINED_SEMANTIC_UNVERIFIED'),'Unknown flag')
                state='unique'
            flags[k,y]=state
    entries=[]; counts=Counter(); keys=Counter()
    for k,targets in sorted(index.items()):
        statuses={flags[k,t] for t in targets}
        status='held' if 'held' in statuses else 'ambiguous' if len(targets)>1 else statuses.pop()
        if status=='ambiguous' and review is not None:
            review[k]=(resolve(k,targets),targets)
        entries.append([k,status,[] if status=='held' else sorted(targets)])
        counts[status]+=sum(targets.values()); keys[status]+=1
    check((sum(counts.values()),len(entries),len(flags))==(22385,9515,9526),'Train coverage mismatch')
    return entries,dict(rows=counts,keys=keys,pairs=len(flags),train_sha256=file_hash(train),review_sha256=file_hash(pairs))
def write(path,txt):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(txt,encoding='utf8',newline='\n')
def stage():
    review={}
    entries,report=build_index(review)
    check(len(review)==10 and all(d['group']!='unknown' for d,_ in review.values()),'Review changed groups before release')
    for entry in entries:
        if entry[1]=='ambiguous':entry.append(review[entry[0]][0])
    REPORT.mkdir(exist_ok=True,parents=True)
    report['ambiguity']=write_report(REPORT,review)
    write(REPORT/'summary.json',json.dumps(report,indent=2))
    write(STAGE/'static/train-index.mjs','export default '+json.dumps(entries,ensure_ascii=False,separators=(',',':'))+';\n')
    shutil.copyfile(ROOT/'scripts/local_g2t/lookup.mjs', STAGE/'static/lookup.mjs')
    for name in ['sentence.mjs','core.mjs','speech.mjs','site-api.mjs','site-runtime.mjs','data.mjs']:
        shutil.copyfile(BASE/'static'/name,STAGE/'static'/name)
    js=(BASE/'static/app.js').read_text('utf8')
    def change(a,b):
        nonlocal js
        check(js.count(a)==1,'Base app changed: '+a[:36])
        js=js.replace(a,b)
    change("import { glossToVietnamese, parseGlossInput }", "import {sentenceForResult,canAutoRead} from './lookup.mjs?v=ambiguity1';\nimport { parseGlossInput }")
    change("sentenceDraft = glossToVietnamese(parseGlossInput($('sentenceGloss').value));", """sentenceDraft = sentenceForResult(parseGlossInput($('sentenceGloss').value), sentenceOrigin);
    $('draftTitle').textContent = sentenceDraft.method==='original' ? 'CÂU TIẾNG VIỆT GỐC' : 'CÂU TIẾNG VIỆT GỢI Ý';
    if (sentenceDraft.choices?.length>1) {
      const draft=sentenceDraft;
      for (const option of draft.choices) {
        const button=element('button', option, 'secondary-button');
        button.type='button';
        button.style='white-space:normal;text-align:left;overflow-wrap:anywhere';
        button.setAttribute('aria-pressed',String(draft.text===option));
        button.addEventListener('click',()=>{
          if (draft!==sentenceDraft) return;
          pendingAutoRead=null;
          sentenceDraft={...draft,method:'original',text:option,requiresReview:true};
          $('sentenceText').textContent=option; $('sentenceOutput').hidden=false;
          $('draftTitle').textContent='CÂU GỐC ĐÃ CHỌN'; $('sentenceUse').disabled=false;
          $('sentenceStatus').textContent='Đã chọn câu. Bấm Đọc tiếng Việt để nghe.';
          $('sentenceChoices').replaceChildren(); useSentence();
          if (sentenceOrigin==='prediction') {
            $('translationTitle').textContent='Câu gốc đã chọn';
            $('translatedText').textContent=option; $('translationNote').textContent='Bạn đã chọn cách diễn đạt. Bấm Đọc câu để nghe.';
          }
        });
        $('sentenceChoices').append(button);
      }
    }""")
    change("sentenceDraft = null; $('sentenceOutput')", "$('sentenceChoices').replaceChildren();\n  sentenceDraft = null; $('sentenceOutput')")
    begin=js.index("    useSentence();\n    $('translation').hidden")
    end=js.index("    readAfterPlayback(); renderSpeech();",begin)
    js=js[:begin]+"""    setSpeechText('', 'manual');
    useSentence();
    const draft=sentenceDraft;
    $('translation').hidden = !result.tokens.length;
    $('translatedText').textContent = draft?.text || '';
    $('translationTitle').textContent = draft?.resolution?.action==='neutral' ? 'Câu gốc trung tính' :
      draft?.resolution?.action==='frequent' ? 'Câu gốc thường gặp' : draft?.method==='original' ? 'Câu tiếng Việt gốc' :
      draft?.method==='rule' ? 'Câu theo quy tắc' : draft?.method==='joined' ? 'Bản ghép gloss' : 'Cần kiểm tra';
    $('translationNote').textContent = draft?.method==='joined' ? 'Cần kiểm tra nghĩa trước khi đọc. Chọn Chỉnh câu để xem lại.' : (draft?.notice || 'Chưa thể chuyển câu.') +
      (draft?.method==='ambiguous' ? ' Bấm Chỉnh câu để chọn.' : draft?.resolution ? ' Bấm Chỉnh câu để đổi cách đọc.' : '');
    if ($('autoRead').checked && canAutoRead(draft)) pendingAutoRead = {result, text:draft.text};
"""+js[end:]
    change("speechOrigin === 'sentence-prediction' && queued.text", "['sentence-prediction','sentence-prediction-original'].includes(speechOrigin) && queued.text")
    change("const suffix = sentenceDraft.method === 'joined'","const suffix = sentenceDraft.method === 'original' ? '-original' : sentenceDraft.method === 'joined'")
    change("'sentence-prediction':", "'sentence-prediction-original':'Câu gốc theo gloss dự đoán', 'sentence-manual-original':'Câu gốc theo gloss nhập tay',\n    'sentence-prediction':")
    change("$('speak').disabled = !ready || active || !state.result?.tokens.length;", "$('speak').disabled = !ready || active || !state.result?.tokens.length || !text.trim();")
    change("  if (!$('speechText').value.trim()) { setSentenceInput(state.result.tokens, 'prediction'); useSentence(); }", "  if (!$('speechText').value.trim()) return;")
    write(STAGE/'static/app.js',js)
    html=(BASE/'index.html').read_text('utf8')
    html=html.replace('app.js?v=studio-1212','app.js?v=train22385-v3').replace('<span>Câu tiếng Việt gợi ý</span>', '<span id="translationTitle">Câu tiếng Việt gợi ý</span>').replace('<span class="subtle-label">CÂU TIẾNG VIỆT GỢI Ý','<span id="draftTitle" class="subtle-label">CÂU TIẾNG VIỆT GỢI Ý')
    html=html.replace('<button id="sentenceUse"', '<div id="sentenceChoices" class="speech-fill-actions"></div><button id="sentenceUse"').replace('<option value="model3">M3 · MS-TCN-Conformer-CTC','<option value="model3" selected>M3 · MS-TCN-Conformer-CTC')
    html=html.replace('Chọn tệp keypoint để xem mô phỏng và nghe câu tiếng Việt.', 'Chọn tệp keypoint để xem mô phỏng và nghe câu tiếng Việt sau khi nhận diện.').replace('Câu gợi ý được tạo theo quy tắc. Hãy kiểm tra lại nghĩa trước khi dùng.', 'Tra cứu theo toàn bộ chuỗi gloss trong 22.385 mẫu train. Khi không khớp, trang dùng quy tắc ghép câu. Câu chưa rõ nghĩa cần được kiểm tra trước khi đọc.')
    write(STAGE/'index.html',html)
    guide=(BASE/'guide.html').read_text('utf8')
    guide=guide.replace('và câu đã khớp quy tắc.', 'và câu đã đủ điều kiện đọc.').replace('<h2 id="train-demo">','''<h2>Tra cứu theo gloss dự đoán</h2><p>Trang tra toàn bộ chuỗi ký hiệu theo thứ tự, bao gồm dấu câu, chữ hoa và chữ thường. Tên tệp không quyết định câu đọc. Trong 10 nhóm có nhiều câu gốc, 4 nhóm dùng câu tương đương phổ biến hơn và 2 nhóm dùng câu gốc trung tính đã rà. 4 nhóm còn lại cần bạn chọn vì khác thời điểm, vai giao tiếp hoặc ý hỏi. Tần suất không quyết định sự khác nhau về nghĩa.</p><p>Để chọn hoặc đổi cách đọc, bấm <strong>Chỉnh câu</strong>, chọn câu gốc phù hợp rồi bấm <strong>Đọc tiếng Việt</strong>. Nếu không tìm thấy, hệ thống thử sắp xếp theo quy tắc. Bản ghép chưa rõ nghĩa, câu nghi vấn hoặc bản ghi bị giữ lại không tự đọc.</p><p>Bạn có thể nhập gloss ngăn cách bằng dấu | trong phần Chỉnh câu và giọng đọc. Thử <strong>Bạn | làm | gì?</strong> để chọn thời điểm, <strong>Trông | ngon!</strong> để xem cách đọc trung tính hoặc <strong>Khi nào?</strong> để xem câu thường gặp.</p><h2 id="train-demo">''')
    write(STAGE/'guide.html',guide)
    print(json.dumps(report,ensure_ascii=False))
if __name__=='__main__': stage()

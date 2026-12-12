"""Pure final-test gates, alignment metrics and durable prediction journal.

No Torch import and no dataset access. Real test access belongs only to the
explicitly authorized evaluation runner after these gates pass.
"""
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path

MODELS=('model1','model2','model3')


def canonical(value):return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode('utf-8')


def digest(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def selection_fingerprint(protocol):
    return hashlib.sha256(canonical({k:v for k,v in protocol.items() if k!='approved'})).hexdigest()


def validate_protocol(p,*,execute):
    if not execute or any(p.get(k) is not True for k in ('approved','selection_locked','research_finalized')):
        raise PermissionError('TEST_LOCKED: explicit execution and approved final model selection are required')
    if p.get('schema')!='DOANTN_FINAL_TEST_V1' or set(p.get('models',{}))!=set(MODELS):raise ValueError('Protocol must freeze all three models')
    if p.get('feature_contract')!='TRIVIS_137_V1' or p.get('decoder')!='greedy' or p.get('batch_size')!=1:
        raise ValueError('Unregistered feature/decoder/evaluation batch')
    if p.get('precision')!='AMP_FP16_MODEL_FP32_CTC' or p.get('seed')!=42:raise ValueError('Unregistered evaluation precision/seed')
    if type(p.get('expected_test_count')) is not int or p['expected_test_count']<1:raise ValueError('Expected test count required')
    if not p.get('evaluation_id') or not p.get('source_revision'):raise ValueError('Evaluation/source identity absent')
    if p.get('source_recovery_sha_verified') is not True:raise PermissionError('Source recovery SHA has not been independently verified')
    hashes=list(p.get('identities',{}).values())+[p.get('recovery_zip_sha256'),p.get('recovery_manifest_sha256')]
    if set(p.get('identities',{}))!={'vocabulary','base_config','split_report','keypoint_mapping','test_csv'}:raise ValueError('Semantic identities absent')
    for model in MODELS:
        r=p['models'][model];hashes.append(r.get('checkpoint_sha256'))
        if r.get('selection_basis')!='minimum_validation_greedy_wer':raise ValueError('Checkpoint must be selected on validation')
        epochs=r.get('completed_epochs');selected=r.get('selected_epoch')
        if type(epochs) is not int or not 1<=epochs<=50 or type(selected) is not int or not 1<=selected<=epochs:raise ValueError('Invalid epoch selection')
        if r.get('stop_reason')=='cap50':
            if epochs!=50:raise ValueError('Training not complete at cap50')
        elif r.get('stop_reason')=='early_stopping':
            if r.get('early_stopping_counter',0)<15:raise ValueError('Early stopping not verified')
        else:raise ValueError('Training completion reason absent')
        if not isinstance(r.get('validation_wer'),(int,float)) or not math.isfinite(r['validation_wer']) or r['validation_wer']<0:raise ValueError('Validation selection evidence absent')
    if any(not isinstance(s,str) or len(s)!=64 or any(c not in '0123456789abcdef' for c in s) for s in hashes):raise ValueError('Unfilled or invalid SHA256')
    winner=min(MODELS,key=lambda m:(p['models'][m]['validation_wer'],m))
    if p.get('primary_model')!=winner:raise ValueError('Primary model must be chosen by validation, never test')
    return selection_fingerprint(p)


def align(ref,hyp):
    """Tie-breaking matches the project's (edits,S,D,I) corpus WER metric."""
    n,m=len(ref),len(hyp);dp=[[(0,0,0,0)]*(m+1) for _ in range(n+1)];back={}
    for i in range(1,n+1):dp[i][0]=(i,0,i,0);back[i,0]='D'
    for j in range(1,m+1):dp[0][j]=(j,0,0,j);back[0,j]='I'
    for i in range(1,n+1):
        for j in range(1,m+1):
            if ref[i-1]==hyp[j-1]:dp[i][j]=dp[i-1][j-1];back[i,j]='C';continue
            a,b,c=dp[i-1][j-1],dp[i-1][j],dp[i][j-1]
            choices=[((a[0]+1,a[1]+1,a[2],a[3]),'S'),((b[0]+1,b[1],b[2]+1,b[3]),'D'),((c[0]+1,c[1],c[2],c[3]+1),'I')]
            score,op=min(choices,key=lambda x:x[0]);dp[i][j]=score;back[i,j]=op
    operations=[];i,j=n,m
    while i or j:
        op=back[i,j]
        operations.append((op,ref[i-1] if op!='I' else None,hyp[j-1] if op!='D' else None))
        i-=op!='I';j-=op!='D'
    return list(reversed(operations))


def score_pairs(pairs,vocabulary):
    total=Counter(C=0,S=0,D=0,I=0,N=0);gloss={};exact=empty=refs=preds=0
    def item(g):return gloss.setdefault(g,Counter(TP=0,FP=0,FN=0,reference_support=0,prediction_support=0))
    for ref,hyp in pairs:
        total['N']+=len(ref);refs+=len(ref);preds+=len(hyp);exact+=ref==hyp;empty+=not hyp
        for g in ref:item(g)['reference_support']+=1
        for g in hyp:item(g)['prediction_support']+=1
        for op,r,h in align(ref,hyp):
            total[op]+=1
            if op=='C':item(r)['TP']+=1
            else:
                if r is not None:item(r)['FN']+=1
                if h is not None:item(h)['FP']+=1
    if not pairs or not total['N']:raise ValueError('No reference tokens')
    c=total['C'];result=dict(total,WER=(total['S']+total['D']+total['I'])/refs,
        substitution_rate=total['S']/refs,deletion_rate=total['D']/refs,insertion_rate=total['I']/refs,
        gloss_precision=c/preds if preds else None,gloss_recall=c/refs,gloss_f1=2*c/(refs+preds),
        exact_sequence_accuracy=exact/len(pairs),empty_prediction_rate=empty/len(pairs),
        prediction_reference_length_ratio=preds/refs,samples=len(pairs),prediction_tokens=preds)
    per=[]
    for g,r in sorted(gloss.items()):
        tp,fp,fn=r['TP'],r['FP'],r['FN']
        per.append(dict(gloss=g,**r,in_vocabulary=g in vocabulary,precision=tp/(tp+fp) if tp+fp else None,
            recall=tp/(tp+fn) if tp+fn else None,f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None))
    supported=[r['f1'] for r in per if r['reference_support']>0]
    result['macro_f1_reference_supported_glosses']=sum(supported)/len(supported)
    return result,per


def atomic_json(path,value):
    path=Path(path);tmp=path.with_name(path.name+'.writing')
    with tmp.open('wb') as f:f.write(canonical(value)+b'\n');f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)


class PredictionJournal:
    def __init__(self,folder,binding,*,resume):
        self.folder=Path(folder);self.records={};self.path=self.folder/'predictions.jsonl'
        if self.folder.exists():
            if not resume:raise FileExistsError('Existing evaluation; use explicit resume, never overwrite')
            if json.loads((self.folder/'binding.json').read_text(encoding='utf-8'))!=binding:raise ValueError('Evaluation binding changed')
        else:
            if resume:raise FileNotFoundError('Requested evaluation resume has no saved journal')
            self.folder.mkdir(parents=True);atomic_json(self.folder/'binding.json',binding)
        if self.path.exists():
            data=self.path.read_bytes();end=data.rfind(b'\n')+1
            if end!=len(data):
                (self.folder/('torn_tail_'+hashlib.sha256(data[end:]).hexdigest()+'.bin')).write_bytes(data[end:])
                with self.path.open('r+b') as f:f.truncate(end);f.flush();os.fsync(f.fileno())
            for line in data[:end].splitlines():
                record=json.loads(line);row=record['row']
                if hashlib.sha256(canonical(row)).hexdigest()!=record['sha256'] or row['key'] in self.records:raise ValueError('Corrupt/duplicate prediction journal')
                self.records[row['key']]=row

    def append(self,row):
        if row['key'] in self.records:raise ValueError('Duplicate key; committed predictions must not replay')
        envelope=dict(row=row,sha256=hashlib.sha256(canonical(row)).hexdigest())
        with self.path.open('ab') as f:f.write(canonical(envelope)+b'\n');f.flush();os.fsync(f.fileno())
        self.records[row['key']]=row

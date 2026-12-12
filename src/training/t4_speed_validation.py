"""Full validation coverage; only equal-length examples share a forward pass."""
from collections import defaultdict
import time
import torch
from src.data.processed import collate
from src.decoding.greedy_decoder import greedy_decode
from src.losses.ctc import ctc_loss
from src.metrics.wer import corpus_wer
from src.training.epoch_engine import _guard
from src.utils.t4_speed_io import GroupPrefetch


def validation_groups(records,maximum):
    if maximum not in (1,2,4,8):raise ValueError('unregistered validation batch')
    by_length=defaultdict(list)
    for i,row in enumerate(records):by_length[row['frames']].append(i)
    return [group[k:k+maximum] for group in by_length.values() for k in range(0,len(group),maximum)]


def evaluate_dataset(model,dataset,device,id_to_gloss,use_amp=False,maximum=1,return_pairs=False):
    from src.training import t4_speed_engine as engine
    if engine.STOP_REQUESTED:raise SystemExit(75)  # Completed-train checkpoint already exists.
    model.eval();pairs=[];loss_sum=0.;loss_count=oov=0;predictions={}
    groups=validation_groups(dataset.records,maximum)
    started=time.monotonic();last_progress=0
    with torch.inference_mode(),GroupPrefetch(dataset,groups,enabled=getattr(dataset,'prefetch_enabled',True)) as reader:
        for index,group in enumerate(groups):
            if engine.STOP_REQUESTED:raise SystemExit(75)
            _guard()
            items=reader.take(index)
            batch=collate([items[i] for i in group])
            x=batch['x'].to(device)
            with torch.autocast(device_type=device.type,enabled=use_amp):logits,lengths=model(x,batch['lengths'])
            hypotheses=greedy_decode(logits,lengths)
            for j,i in enumerate(group):
                item=items[i];prediction=[id_to_gloss[v] for v in hypotheses[j]]
                predictions[i]=prediction
                pairs.append((item['glosses'],prediction))
                if any(v is None for v in item['ids']):oov+=1;continue
                target=torch.tensor(item['ids'],dtype=torch.long,device=device)
                try:loss=ctc_loss(logits[j:j+1,:lengths[j]].float(),target,lengths[j:j+1],torch.tensor([len(target)]))
                except ValueError:continue
                loss_sum+=float(loss);loss_count+=1
            if len(pairs)//500>last_progress:
                last_progress=len(pairs)//500
                print('T4_VALIDATION_PROGRESS',dict(model=getattr(model,'variant','model'),
                      samples=len(pairs),total=len(dataset.records),seconds=time.monotonic()-started),flush=True)
    result={**corpus_wer(pairs),'ctc_loss_valid_only':loss_sum/loss_count if loss_count else None,
            'ctc_loss_count':loss_count,'oov_sentence_count':oov,'sample_count':len(pairs)}
    print('T4_VALIDATION_COMPLETE',dict(samples=len(pairs),batch_limit=maximum,
                                    seconds=time.monotonic()-started),flush=True)
    if return_pairs:result['_predictions']=predictions
    return result


def loader_factory(dataset,**kwargs):
    assert not kwargs.get('shuffle')
    class Loader:
        pass
    loader=Loader();loader.dataset=dataset
    return loader

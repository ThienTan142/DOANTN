import csv
import hashlib
import json
from datetime import datetime,timezone
import yaml
from app.settings import MODELS
from app.errors import AppError
from app.store import parse_metrics


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(4*1024**2),b''):h.update(block)
    return h.hexdigest()


def validate_model(model):
    if model not in MODELS:raise AppError(422,'MODEL_ID','Chọn M1, M2 hoặc M3.')
    return model


def verify_identity(settings,model,identity):
    """Inference may move hardware; semantic data/model identities may not move."""
    config=yaml.safe_load((settings.root/'configs/base.yaml').read_text(encoding='utf-8'))
    expected=dict(variant=model,feature_contract=config['feature_contract'],source_revision=config['dataset_revision'],
        vocabulary_sha256=digest(settings.root/'data/vocabulary.json'),
        split_report_sha256=digest(settings.root/'data/splits/split_report.json'),
        training_config_sha256=digest(settings.root/'configs/base.yaml'))
    if any(identity.get(key)!=value for key,value in expected.items()):
        raise ValueError('Checkpoint model/data/vocabulary/split/config identity mismatch')


def checkpoint_path(settings,model,kind):
    validate_model(model)
    if kind not in ('best','latest'):raise AppError(422,'CHECKPOINT_KIND','Chọn best hoặc latest.')
    path=settings.model_dir/model/('best.pt' if kind=='best' else 'last.pt')
    if not path.resolve().is_relative_to(settings.model_dir):raise AppError(403,'CHECKPOINT_PATH','Checkpoint không thuộc registry local.')
    return path


def require_checkpoint(settings,model,kind):
    path=checkpoint_path(settings,model,kind);sidecar=path.with_name(path.name+'.sha256')
    if not path.is_file() or not sidecar.is_file():raise AppError(409,'MODEL_NOT_READY','Checkpoint local chưa sẵn sàng. Hãy đồng bộ checkpoint đã chọn từ Kaggle.')
    before=path.stat()
    try:expected=sidecar.read_text(encoding='ascii').strip()
    except UnicodeError:raise AppError(409,'CHECKPOINT_HASH','Không đọc được checksum checkpoint.')
    if digest(path)!=expected or path.stat().st_mtime_ns!=before.st_mtime_ns:
        raise AppError(409,'CHECKPOINT_HASH','Checkpoint đang thay đổi hoặc checksum không khớp. Chưa chạy inference.')
    return path,expected


def models(settings):
    result=[]
    for model,info in MODELS.items():
        points={}
        for kind in ('best','latest'):
            p=checkpoint_path(settings,model,kind)
            present=p.is_file() and p.with_name(p.name+'.sha256').is_file()
            points[kind]=dict(present=present,bytes=p.stat().st_size if present else None,
                updatedAt=datetime.fromtimestamp(p.stat().st_mtime,timezone.utc).isoformat() if present else None)
        result.append(dict(id=model,**info,checkpoints=points,available=any(p['present'] for p in points.values()),
                           status='RESEARCH_CHECKPOINT',finalSelected=False))
    return result


def training(settings,store):
    result=[]
    for model in MODELS:
        snapshot=store.metrics(model)
        if snapshot is None:
            path=settings.model_dir/model/'history.csv'
            if path.is_file() and path.stat().st_size<=1024**2:
                try:
                    rows=parse_metrics(path.read_bytes())
                    snapshot=dict(modelId=model,source='local',sourceLabel='Lịch sử checkpoint local',
                        updatedAt=datetime.fromtimestamp(path.stat().st_mtime,timezone.utc).isoformat(),rows=rows)
                except AppError:snapshot=None
        result.append(snapshot or dict(modelId=model,source='unavailable',sourceLabel='Chưa có metrics',updatedAt=None,rows=[]))
    return dict(models=result,liveKaggle=False,testLocked=True,maxTotalEpochs=50)


def project_info(settings):
    config=yaml.safe_load((settings.root/'configs/base.yaml').read_text(encoding='utf-8'))
    split=json.loads((settings.root/'data/splits/split_report.json').read_text(encoding='utf-8')) if (settings.root/'data/splits/split_report.json').is_file() else {}
    vocab_path=settings.root/'data/vocabulary.json'
    vocab=json.loads(vocab_path.read_text(encoding='utf-8')) if vocab_path.is_file() else {}
    return dict(featureContract=config['feature_contract'],sourceRevision=config['dataset_revision'],
                vocabularySize=len(vocab.get('gloss_to_id',{})),splitRows={k:v for k,v in split.get('split_rows',{}).items() if k in ('train','validation')},
                testLocked=True,maxTotalEpochs=50,effectiveBatch=16,liveKaggle=False,device='cpu')

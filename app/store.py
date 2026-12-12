"""App-only SQLite metadata. No training files or raw keypoints are written."""
import csv
from datetime import datetime,timezone
import hashlib
import io
import json
import math
from pathlib import Path
import sqlite3
from contextlib import contextmanager
from app.errors import AppError

COLS=('epoch','train_loss','train_wer','val_wer','val_ctc_loss_valid_only','lr','seconds','peak_gpu_mib')


def now():return datetime.now(timezone.utc).isoformat()


def parse_metrics(content):
    if not content or len(content)>1024**2:raise AppError(413,'METRICS_SIZE','CSV metrics phải nhỏ hơn 1 MiB.')
    try:
        reader=csv.DictReader(io.StringIO(content.decode('utf-8-sig')))
        if not reader.fieldnames or len(reader.fieldnames)!=len(COLS) or set(reader.fieldnames)!=set(COLS):raise ValueError('Wrong headers')
        rows=[];seen=set()
        for raw in reader:
            if None in raw:raise ValueError('Extra CSV fields')
            if len(rows)>=50:raise ValueError('Too many epochs')
            row={k:(None if not raw[k] and k=='val_ctc_loss_valid_only' else float(raw[k])) for k in COLS}
            epoch=row['epoch']
            if epoch is None or not epoch.is_integer() or not 1<=epoch<=50 or epoch in seen:raise ValueError('Bad epoch')
            if any(v is not None and (not math.isfinite(v) or v<0) for v in row.values()):raise ValueError('Bad number')
            seen.add(epoch);row['epoch']=int(epoch);rows.append(row)
        if not rows:raise ValueError('No metrics')
        return sorted(rows,key=lambda r:r['epoch'])
    except (ValueError,KeyError,TypeError,UnicodeError,csv.Error) as e:
        raise AppError(422,'METRICS_FORMAT','CSV cần đúng các cột history.csv, số hữu hạn và epoch trong 1–50.') from e


class Store:
    def __init__(self,path):
        self.path=Path(path);self.path.parent.mkdir(parents=True,exist_ok=True)
        with self.connect() as db:
            db.executescript('CREATE TABLE IF NOT EXISTS predictions(id TEXT PRIMARY KEY,created TEXT NOT NULL,payload TEXT NOT NULL);'
                'CREATE TABLE IF NOT EXISTS metric_imports(model TEXT PRIMARY KEY,created TEXT NOT NULL,sha TEXT NOT NULL,payload TEXT NOT NULL);')

    @contextmanager
    def connect(self):
        db=sqlite3.connect(self.path,timeout=3)
        try:
            db.execute('PRAGMA journal_mode=WAL');yield db;db.commit()
        except Exception:db.rollback();raise
        finally:db.close()

    def add(self,result):
        with self.connect() as db:
            db.execute('INSERT INTO predictions VALUES(?,?,?)',(result['id'],result['createdAt'],json.dumps(result,ensure_ascii=False)))
            db.execute('DELETE FROM predictions WHERE id NOT IN (SELECT id FROM predictions ORDER BY created DESC LIMIT 1000)')

    def history(self,page,size):
        with self.connect() as db:
            total=db.execute('SELECT COUNT(*) FROM predictions').fetchone()[0]
            rows=db.execute('SELECT payload FROM predictions ORDER BY created DESC LIMIT ? OFFSET ?',(size,(page-1)*size)).fetchall()
        return dict(items=[json.loads(r[0]) for r in rows],pagination=dict(page=page,pageSize=size,totalItems=total))

    def clear(self):
        with self.connect() as db:db.execute('DELETE FROM predictions')

    def import_metrics(self,model,content):
        rows=parse_metrics(content)
        value=dict(modelId=model,source='imported',sourceLabel='CSV do bạn nhập',updatedAt=now(),sha256=hashlib.sha256(content).hexdigest(),rows=rows)
        with self.connect() as db:
            db.execute('INSERT OR REPLACE INTO metric_imports VALUES(?,?,?,?)',(model,value['updatedAt'],value['sha256'],json.dumps(value)))
        return value

    def metrics(self,model):
        with self.connect() as db:r=db.execute('SELECT payload FROM metric_imports WHERE model=?',(model,)).fetchone()
        return json.loads(r[0]) if r else None

from dataclasses import dataclass
from pathlib import Path
import os


ROOT=Path(__file__).resolve().parents[1]
MODELS={
    'model1':dict(alias='M1',name='MS-BiLSTM-CTC',parameters=4271022,detail='BiLSTM hai chiều'),
    'model2':dict(alias='M2',name='MS-TCN-BiLSTM-CTC',parameters=4861486,detail='TCN đa tỉ lệ + BiLSTM'),
    'model3':dict(alias='M3',name='MS-TCN-Conformer-CTC',parameters=8043054,detail='TCN đa tỉ lệ + Conformer'),
}


@dataclass
class Settings:
    root:Path=ROOT
    data_dir:Path|None=None
    model_dir:Path|None=None
    python:str|None=None
    max_upload:int=24*1024**2
    max_expanded:int=64*1024**2
    max_frames:int=1200
    timeout:int=90

    def __post_init__(self):
        self.root=Path(self.root).resolve()
        self.data_dir=Path(self.data_dir or os.environ.get('DOANTN_WEB_DATA',self.root/'.state/web')).resolve()
        self.model_dir=Path(self.model_dir or os.environ.get('DOANTN_WEB_MODELS',self.root/'checkpoints')).resolve()
        import sys
        self.python=self.python or os.environ.get('DOANTN_WEB_PYTHON',sys.executable)

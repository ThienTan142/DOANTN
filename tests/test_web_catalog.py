"""Checkpoint semantic identity checks require no Torch and no real weights."""
import json
import subprocess
import sys
import pytest
from app.catalog import verify_identity,digest
from app.settings import Settings,ROOT


def test_checkpoint_semantic_identity_rejects_changed_vocabulary_and_split(tmp_path):
    (tmp_path/'configs').mkdir();(tmp_path/'data/splits').mkdir(parents=True)
    (tmp_path/'configs/base.yaml').write_text('feature_contract: TRIVIS_137_V1\ndataset_revision: fixture\n')
    (tmp_path/'data/vocabulary.json').write_text('{}')
    report=tmp_path/'data/splits/split_report.json';report.write_text('{}')
    identity=dict(variant='model1',feature_contract='TRIVIS_137_V1',source_revision='fixture',
        vocabulary_sha256=digest(tmp_path/'data/vocabulary.json'),split_report_sha256=digest(report),
        training_config_sha256=digest(tmp_path/'configs/base.yaml'))
    verify_identity(Settings(root=tmp_path),'model1',identity)
    with pytest.raises(ValueError):verify_identity(Settings(root=tmp_path),'model2',identity)
    report.write_text('{"changed":true}')
    with pytest.raises(ValueError):verify_identity(Settings(root=tmp_path),'model1',identity)


def test_http_process_import_does_not_load_torch():
    result=subprocess.run([sys.executable,'-c',
        "import app.server,sys; assert 'torch' not in sys.modules; print('NO_TORCH_IMPORT_PASS')"],
        cwd=ROOT,capture_output=True,text=True,timeout=15)
    assert result.returncode==0,result.stderr
    assert 'NO_TORCH_IMPORT_PASS' in result.stdout

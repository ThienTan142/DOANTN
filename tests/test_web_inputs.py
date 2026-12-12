import io
import numpy as np
import pytest
from app.settings import Settings
from app.inputs import parse_sample
from app.errors import AppError


def npy(value):
    f=io.BytesIO();np.save(f,value,allow_pickle=False);return f.getvalue()


def test_processed_roundtrip_and_missing_mask_preview(tmp_path):
    x=np.zeros((8,137,7),np.float32);x[:,:,3]=1;x[0,:,4:]=0
    result=parse_sample(npy(x),'motion.npy','demo',Settings(root=tmp_path))
    assert np.array_equal(result.features,x)
    assert result.summary['frames']==8 and result.summary['landmarks']==137
    assert len(result.preview['frames'])==8


def test_compact_reuses_original_preprocessor(tmp_path):
    from src.data.compact import materialize_features
    x=np.ones((6,137,4),np.float32);x[:,43,0]=.3;x[:,44,0]=.7
    result=parse_sample(npy(x),'raw.npy','validation',Settings(root=tmp_path))
    assert np.array_equal(result.features,materialize_features(x))


@pytest.mark.parametrize('value',[np.zeros((3,75,7)),np.zeros((0,137,7)),np.full((3,137,7),np.nan)])
def test_bad_shape_or_nonfinite_features_rejected(tmp_path,value):
    with pytest.raises(AppError):parse_sample(npy(value),'bad.npy','demo',Settings(root=tmp_path))


def test_test_split_and_object_arrays_rejected(tmp_path):
    x=np.zeros((3,137,7),np.float32)
    with pytest.raises(AppError) as e:parse_sample(npy(x),'sample.npy','test',Settings(root=tmp_path))
    assert e.value.code=='TEST_LOCKED'
    f=io.BytesIO();np.save(f,np.array([object()],dtype=object),allow_pickle=True)
    with pytest.raises(AppError):parse_sample(f.getvalue(),'object.npy','demo',Settings(root=tmp_path))


def test_oversized_npy_header_is_rejected_before_allocation(tmp_path):
    f=io.BytesIO();np.lib.format.write_array_header_1_0(f,dict(descr='<f4',fortran_order=False,shape=(10**9,137,7)))
    with pytest.raises(AppError):parse_sample(f.getvalue(),'huge.npy','demo',Settings(root=tmp_path))


def test_raw553_npz_matches_training_preprocessing(tmp_path):
    from tests.test_compact import make_sample
    from src.data.compact import select_raw137,materialize_features
    raw=make_sample();f=io.BytesIO()
    np.savez_compressed(f,**raw,fps=np.array(30),split=np.array('train'))
    result=parse_sample(f.getvalue(),'raw.npz','train',Settings(root=tmp_path))
    assert result.summary['fps']==30 and result.summary['format']=='raw553'
    np.testing.assert_array_equal(result.features,materialize_features(select_raw137(raw)))


def test_npz_bytes_test_metadata_and_duplicate_members_rejected(tmp_path):
    import zipfile
    import warnings
    x=np.zeros((3,137,7),np.float32);f=io.BytesIO()
    np.savez(f,features=x,split=np.array(b'test'))
    with pytest.raises(AppError) as error:parse_sample(f.getvalue(),'x.npz','demo',Settings(root=tmp_path))
    assert error.value.code=='TEST_LOCKED'
    f=io.BytesIO()
    with zipfile.ZipFile(f,'w') as z,warnings.catch_warnings():
        warnings.simplefilter('ignore',UserWarning)
        z.writestr('features.npy',npy(x));z.writestr('features.npy',npy(x))
    with pytest.raises(AppError):parse_sample(f.getvalue(),'x.npz','demo',Settings(root=tmp_path))


def test_features_with_motion_across_missing_landmarks_rejected(tmp_path):
    x=np.zeros((3,137,7),np.float32);x[:,:,3]=1
    x[1,0,3]=0;x[2,0,4]=.5
    with pytest.raises(AppError):parse_sample(npy(x),'x.npy','demo',Settings(root=tmp_path))

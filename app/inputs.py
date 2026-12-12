"""Bounded, pickle-free keypoint inputs; exactly the training preprocessing."""
from dataclasses import dataclass
import hashlib
import io
import math
from pathlib import PurePosixPath
import zipfile
import numpy as np
from app.errors import AppError
from src.data.compact import materialize_features,select_raw137

PARTS={'left_hand':(0,21),'right_hand':(21,42),'body':(42,55),'face':(55,137)}
RAW_KEYS={f'{p}_{suffix}' for p in ('left_hand','right_hand','pose','face') for suffix in ('pts','conf')}


@dataclass
class Sample:
    features:np.ndarray
    summary:dict
    preview:dict


def read_array(stream,settings):
    """Read a bounded header before NumPy can allocate the declared array."""
    position=stream.tell();version=np.lib.format.read_magic(stream)
    reader={(1,0):np.lib.format.read_array_header_1_0,(2,0):np.lib.format.read_array_header_2_0}.get(version)
    if reader is None:raise ValueError('NPY version not supported')
    shape,_,dtype=reader(stream,max_header_size=4096)
    if dtype.hasobject or dtype.kind not in 'fiuUS' or dtype.itemsize>1024:raise ValueError('Unsafe array dtype')
    if len(shape)>3 or any(type(n) is not int or n<0 for n in shape):raise ValueError('Invalid shape')
    count=math.prod(shape)
    if count*dtype.itemsize>settings.max_expanded or count>settings.max_frames*553*4:raise ValueError('Array too large')
    if shape and shape[0]>settings.max_frames:raise ValueError('Too many frames')
    stream.seek(position)
    return np.load(stream,allow_pickle=False,max_header_size=4096)


def parse_sample(content,filename,source_split,settings):
    if source_split not in ('demo','train','validation'):
        raise AppError(403,'TEST_LOCKED','Tập test đang khóa; chỉ dùng mẫu demo, train hoặc validation.')
    name=str(filename or '').replace('\\','/')
    if any(p.casefold()=='test' for p in PurePosixPath(name).parts):
        raise AppError(403,'TEST_LOCKED','Không xử lý tệp thuộc thư mục test đã khóa.')
    name=name.rsplit('/',1)[-1][:160]
    if not name.lower().endswith(('.npy','.npz')):raise AppError(415,'FILE_TYPE','Chọn tệp keypoint .npy hoặc .npz.')
    if not content or len(content)>settings.max_upload:raise AppError(413,'FILE_SIZE','Tệp trống hoặc vượt giới hạn 24 MiB.')
    fps=None
    try:
        if name.lower().endswith('.npz'):
            with zipfile.ZipFile(io.BytesIO(content)) as z:
                entries=z.infolist();names=[e.filename for e in entries]
                allowed={k+'.npy' for k in RAW_KEYS|{'features','compact','fps','split'}}
                if len(names)!=len(set(names)) or not names or len(names)>12 or any(n not in allowed for n in names):
                    raise ValueError('Unknown or duplicate NPZ members')
                if sum(e.file_size for e in entries)>settings.max_expanded:raise ValueError('Expanded archive too large')
                arrays={}
                for entry in entries:
                    with z.open(entry) as f:arrays[entry.filename[:-4]]=read_array(f,settings)
            if 'split' in arrays:
                split_value=np.asarray(arrays['split']).item()
                if isinstance(split_value,bytes):split_value=split_value.decode('utf-8')
                if str(split_value).casefold()=='test':raise AppError(403,'TEST_LOCKED','Metadata đánh dấu mẫu thuộc tập test đã khóa.')
            if 'fps' in arrays:
                fps=float(np.asarray(arrays['fps']).item())
                if not np.isfinite(fps) or not 1<=fps<=240:raise ValueError('Invalid FPS')
            choices=int('features' in arrays)+int('compact' in arrays)+int(RAW_KEYS<=arrays.keys())
            if choices!=1:raise ValueError('Choose exactly one data representation')
            if 'features' in arrays:value=arrays['features'];kind='features137'
            elif 'compact' in arrays:value=arrays['compact'];kind='raw137'
            else:value=select_raw137(arrays);kind='raw553'
        else:
            value=read_array(io.BytesIO(content),settings)
            kind='features137' if value.ndim==3 and value.shape[-1]==7 else 'raw137'
        if value.ndim!=3 or value.shape[1] !=137 or value.shape[2] not in (4,7):raise ValueError('Expected [T,137,4] or [T,137,7]')
        if not 1<=len(value)<=settings.max_frames or value.dtype.kind not in 'fiu':raise ValueError('Invalid frame count or dtype')
        if value.shape[-1]==4:features=materialize_features(value)
        else:
            features=np.asarray(value,dtype=np.float32)
            if not np.isfinite(features).all():raise ValueError('Nonfinite features')
            if np.any((features[:,:,3]<0)|(features[:,:,3]>1)):raise ValueError('Confidence outside [0,1]')
            if not np.allclose(features[0,:,4:],0,atol=1e-6):raise ValueError('First-frame velocity must be zero')
            observed=features[:,:,3]>0
            if np.any(np.abs(features[:,:,:3][~observed])>1e-6):raise ValueError('Missing coordinates must be zero')
            motion=np.zeros_like(features[:,:,:3])
            both=observed[1:] & observed[:-1]
            motion[1:]=np.where(both[:,:,None],features[1:,:,:3]-features[:-1,:,:3],0)
            if not np.allclose(features[:,:,4:],motion,rtol=1e-4,atol=1e-5):raise ValueError('Motion does not match mask-aware frame differences')
        if not np.isfinite(features).all():raise ValueError('Nonfinite canonical features')
    except AppError:raise
    except (ValueError,TypeError,KeyError,EOFError,OSError,zipfile.BadZipFile,OverflowError,RuntimeError) as e:
        raise AppError(422,'KEYPOINT_FORMAT','Không đọc được keypoint. Cần đúng thứ tự 137 điểm và hợp đồng TRIVIS_137_V1.') from e
    valid=features[:,:,3]>0
    coverage={part:round(float(valid[:,a:b].mean()),4) for part,(a,b) in PARTS.items()}
    warnings=[]
    if not valid.any():warnings.append('Toàn bộ landmark bị thiếu; kết quả nhận dạng có thể không sử dụng được.')
    if float(valid[:,:42].mean())<.4:warnings.append('Tỉ lệ landmark bàn tay thấp; hãy kiểm tra mẫu đầu vào.')
    if np.max(np.abs(features[:,:,:2]))>50:warnings.append('Tọa độ XY có giá trị lớn; kiểm tra tiền xử lý và scale.')
    indices=np.unique(np.linspace(0,len(features)-1,min(180,len(features)),dtype=int))
    points=np.concatenate([features[indices,:,:2],features[indices,:,3:4]],axis=-1)
    points=np.where(valid[indices,:,None],points,0)
    summary=dict(filename=name,sha256=hashlib.sha256(content).hexdigest(),format=kind,
                 sourceSplit=source_split,frames=len(features),landmarks=137,channels=7,fps=fps,
                 validRatio=round(float(valid.mean()),4),partCoverage=coverage,warnings=warnings)
    preview=dict(frameIndices=indices.tolist(),frames=np.round(points,5).tolist())
    return Sample(features,summary,preview)

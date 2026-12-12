import hashlib
from src.utils.t4_hash_cache import VerifiedFileHash


def test_hash_is_reused_only_while_file_signature_matches(tmp_path):
    path=tmp_path/'feature.npy';path.write_bytes(b'original');calls=[]
    def hash_file(p):calls.append(p);return hashlib.sha256(p.read_bytes()).hexdigest()
    verified=VerifiedFileHash(hash_file)
    assert verified(path)==verified(path)
    assert len(calls)==1
    path.write_bytes(b'changed-more-bytes')
    assert verified(path)==hashlib.sha256(path.read_bytes()).hexdigest()
    assert len(calls)==2


def test_replaced_file_never_reuses_previous_inode_receipt(tmp_path):
    path=tmp_path/'feature.npy';path.write_bytes(b'old');calls=[]
    def hash_file(p):calls.append(p);return hashlib.sha256(p.read_bytes()).hexdigest()
    verified=VerifiedFileHash(hash_file);before=verified(path)
    replacement=tmp_path/'new';replacement.write_bytes(b'new');replacement.replace(path)
    assert verified(path)!=before and len(calls)==2


def test_concurrent_modification_fails_closed(tmp_path):
    path=tmp_path/'feature.npy';path.write_bytes(b'old')
    def changing(p):p.write_bytes(p.read_bytes()+b'changed');return 'unverified'
    import pytest
    with pytest.raises(IOError):VerifiedFileHash(changing)(path)

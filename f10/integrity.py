"""Artifact integrity helpers preserved from the original implementation."""
import hashlib,json
from pathlib import Path
import torch

def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def state_sha256(state):
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        tensor = value.detach().cpu().contiguous()
        header = json.dumps(
            [name, str(tensor.dtype), list(tensor.shape)], separators=(",", ":")
        ).encode("utf-8")
        digest.update(len(header).to_bytes(8, "big"))
        digest.update(header)
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()

def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8');temp.replace(path)

def tree_fingerprint(value):
    def canonical(x):
        if torch.is_tensor(x):
            a=x.detach().cpu().contiguous().numpy()
            return dict(dtype=str(a.dtype),shape=list(a.shape),sha256=hashlib.sha256(a.tobytes()).hexdigest())
        if isinstance(x,dict):return {str(k):canonical(v) for k,v in sorted(x.items())}
        if isinstance(x,(tuple,list)):return [canonical(v) for v in x]
        return x
    return hashlib.sha256(json.dumps(canonical(value),sort_keys=True,separators=(',',':')).encode()).hexdigest()


def source_fingerprints():
    """Hash only portable implementation/configuration, never outputs or tests."""
    root=Path(__file__).resolve().parents[1]
    paths=list((root/'f10').rglob('*.py'))+list((root/'configs').rglob('*.json'))+list((root/'configs').rglob('*.md'))
    return {str(p.relative_to(root)):file_sha256(p) for p in sorted(paths)}


def finite_tree(value):
    if torch.is_tensor(value):return bool(torch.isfinite(value).all())
    if isinstance(value,dict):return all(finite_tree(v) for v in value.values())
    if isinstance(value,(tuple,list)):return all(finite_tree(v) for v in value)
    return True

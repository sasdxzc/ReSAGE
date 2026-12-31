"""Only raw CSV data may be external; all model assets and outputs are local."""
import os
from pathlib import Path
PACKAGE_ROOT=Path(__file__).resolve().parents[1]
def local_path(path):
    value=Path(path).expanduser()
    value=(value if value.is_absolute() else PACKAGE_ROOT/value).resolve()
    if not value.is_relative_to(PACKAGE_ROOT):raise ValueError('Model assets and outputs must stay inside F10: '+str(value))
    return value
workspace_path=local_path
def data_root(path=None):
    value=Path(path or os.environ.get('F10_DATA_ROOT') or 'dataset').expanduser()
    return (value if value.is_absolute() else PACKAGE_ROOT/value).resolve()
def case_key(dataset,backbone,horizon):return Path(backbone)/dataset/('L96_H'+str(horizon))
def default_backbone(dataset,backbone,horizon):return PACKAGE_ROOT/'checkpoints'/case_key(dataset,backbone,horizon)/'backbone/checkpoint.pt'
def default_artifact(dataset,backbone,horizon):return PACKAGE_ROOT/'checkpoints'/case_key(dataset,backbone,horizon)/'artifact.pt'

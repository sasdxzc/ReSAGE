"""Build chronological windows with the frozen training normalization."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from f10.integrity import file_sha256
from f10.vendor.timefeatures import time_features


def load_series(cfg, bb):
    h = cfg.pred_len
    data=Path(cfg.root_path)/cfg.data_path
    assert file_sha256(data)==bb.manifest['data_sha256']
    frame=pd.read_csv(data)
    pre=bb.manifest['preprocessing']
    values=(frame[pre['columns']].to_numpy(np.float64)-np.array(pre['mean']))/np.array(pre['scale'])
    marks=time_features(pd.to_datetime(frame['date']).to_numpy(),freq=cfg.freq).T
    n=len(frame);tr=int(n*.2);te=tr+int(n*.05)
    def series(begin,end):
        return (*(torch.as_tensor(v[begin-96:end],device='cuda',dtype=torch.float32).contiguous() for v in (values,marks)),end-begin-h+1)
    return series, tr, te, n

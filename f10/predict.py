"""Forecast from observed windows; no labels or evaluation metrics are requested."""
import torch
import numpy as np
import pandas as pd
from .runtime import F10Runtime
from .training import load_artifact
from .paths import local_path
from .integrity import write_json
from .vendor.timefeatures import time_features


class F10Predictor:
    """Consecutive standardized [96,C] observations in, [H,C] forecast out.

    Once H observations have arrived, the current input's final H rows are the
    complete outcome of the oldest pending forecast. Only these observed rows
    update the online learners; no future target argument is accepted.
    """
    def __init__(self,backbone,config,checkpoint,dataset,stream_offset):
        self.backbone=backbone;self.config=config
        model,_,seed=load_artifact(checkpoint,config,dataset,backbone,backbone.device)
        self.runtime=F10Runtime(model,config,dataset,backbone.device,bootstrap=seed,stream_offset=stream_offset)

    @torch.no_grad()
    def predict(self,x,marks):
        x=torch.as_tensor(x,device=self.backbone.device,dtype=torch.float32)
        marks=torch.as_tensor(marks,device=self.backbone.device,dtype=torch.float32)
        origin=self.runtime.next_issue;h=self.config.horizon
        if x.shape!=(96,self.runtime.channels) or marks.ndim!=2 or marks.shape[0]!=96:
            raise ValueError('Expected one [96,C] input window and matching time features')
        if not bool(torch.isfinite(x).all() and torch.isfinite(marks).all()):raise ValueError('Nonfinite input')
        if self.runtime.context.last_x is not None and not torch.equal(x[:-1],self.runtime.context.last_x[1:]):
            raise ValueError('Prediction windows must advance exactly one observation')
        if origin>=h:self.runtime.release(origin-h,x[-h:],current_step=origin)
        base,hidden=self.backbone(x[None],marks[None])
        return self.runtime.issue(origin,x,base[0],hidden[0])['prediction']


def predict_csv(native,backbone,config,checkpoint,input_csv,output,first_row=None,count=1,stream_offset=None):
    frame=pd.read_csv(input_csv);prep=backbone.manifest['preprocessing']
    if 'date' not in frame:raise ValueError('Prediction CSV requires a date column')
    first_row=len(frame) if first_row is None else first_row
    if count<1 or first_row<96 or first_row+count-1>len(frame):raise ValueError('Insufficient observed rows for requested forecasts')
    mean=np.asarray(prep['mean']);scale=np.asarray(prep['scale'])
    values=(frame[prep['columns']].to_numpy(dtype=np.float64)-mean)/scale
    dates=pd.to_datetime(frame['date']);marks=time_features(dates.to_numpy(),freq=native.freq).T
    offset=first_row-96 if stream_offset is None else stream_offset
    predictor=F10Predictor(backbone,config,checkpoint,native.dataset,offset)
    output=local_path(output)
    if output.exists():raise FileExistsError(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    # Disk-backed output prevents Traffic forecasts from growing RAM with count.
    forecast=np.lib.format.open_memmap(output,mode='w+',dtype=np.float32,shape=(count,config.horizon,native.enc_in))
    for origin in range(count):
        end=first_row+origin
        prediction=predictor.predict(values[end-96:end],marks[end-96:end]).cpu().numpy()
        forecast[origin]=(prediction*scale+mean).astype(np.float32)
    forecast.flush();del forecast
    predictor.runtime.finish()
    result=dict(status='complete',dataset=native.dataset,horizon=config.horizon,channels=prep['columns'],
        first_forecast_row=first_row,count=count,stream_offset=offset,updates=predictor.runtime.next_release,
        output=str(output),shape=[count,config.horizon,native.enc_in],units='original CSV units',
        last_observation=str(dates.iloc[first_row+count-2]),feedback='complete-H observed rows only; no tail flush')
    write_json(output.with_suffix('.json'),result)
    return result

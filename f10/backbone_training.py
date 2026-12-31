"""Train iTransformer for fixed epochs using training observations only."""
import time
from pathlib import Path
import torch
from .data import data_provider, set_seed
from .integrity import file_sha256, state_sha256, write_json
from .backbone import build_model, forecast, identity, architecture_config, backbone_sources, projection_metadata
from .paths import local_path


def train_backbone(native, output, device='cuda:0'):
    output=local_path(output);output.mkdir(parents=True,exist_ok=True)
    checkpoint=output/'checkpoint.pt';metadata_path=output/'metadata.json'
    if any(p.exists() for p in (checkpoint,metadata_path,output/'projection.pt')):
        raise FileExistsError('Backbone artifacts already exist')
    if native.train_epochs<1:raise ValueError('train_epochs must be positive')
    set_seed(native.seed);device=torch.device(device)
    sources=backbone_sources();data_path=Path(native.root_path)/native.data_path
    data_hash=file_sha256(data_path);dataset,loader=data_provider(native,'train')
    if not len(loader):raise ValueError('Training requires at least one batch')
    model=build_model(native).to(device)
    optimizer=torch.optim.Adam(model.parameters(),lr=native.learning_rate,weight_decay=native.weight_decay)
    history=[];steps=0;started=time.perf_counter()
    for epoch in range(native.train_epochs):
        model.train();total=0.;elements=0
        for x,y,marks,_ in loader:
            x=x.to(device,dtype=torch.float32);marks=marks.to(device,dtype=torch.float32)
            target=y[:,-native.pred_len:].to(device,dtype=torch.float32)
            optimizer.zero_grad(set_to_none=True);prediction=forecast(model,native,x,marks)
            loss=(prediction-target).square().mean()
            if not bool(torch.isfinite(loss)):raise FloatingPointError('Nonfinite training loss')
            loss.backward();optimizer.step();steps+=1
            total+=float(loss.detach())*target.numel();elements+=target.numel()
        history.append(dict(epoch=epoch+1,train_mse=total/elements,learning_rate=optimizer.param_groups[0]['lr'],steps=steps))
        print('F10_BACKBONE_EPOCH',epoch+1,history[-1]['train_mse'],flush=True)
        for group in optimizer.param_groups:group['lr']*=native.lr_decay
    if sources!=backbone_sources() or file_sha256(data_path)!=data_hash:raise RuntimeError('Training source/data changed')
    state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    with checkpoint.open('xb') as handle:torch.save(state,handle)
    generator=torch.Generator(device='cpu').manual_seed(2026)
    projection=torch.linalg.qr(torch.randn(native.d_model,8,generator=generator),mode='reduced').Q
    with (output/'projection.pt').open('xb') as handle:torch.save(projection,handle)
    ident=identity(native)
    manifest=dict(schema='F10-backbone-v1',identity=ident,**ident,architecture_config=architecture_config(native),
        native_config={k:str(v) if isinstance(v,Path) else v for k,v in vars(native).items()},
        data_sha256=data_hash,source_sha256=sources,state_sha256=state_sha256(state),checkpoint_sha256=file_sha256(checkpoint),
        projection_metadata=projection_metadata(native),projection_file_sha256=file_sha256(output/'projection.pt'),
        preprocessing=dict(columns=dataset.feature_columns,mean=dataset.scaler.mean_.tolist(),scale=dataset.scaler.scale_.tolist()),
        formal=True,train_windows=len(dataset),checkpoint_selection='last epoch; training data only',
        optimizer='Adam',seed=native.seed,epochs=native.train_epochs,steps=steps,history=history,
        elapsed_seconds=time.perf_counter()-started,torch_version=str(torch.__version__))
    write_json(metadata_path,manifest)
    return checkpoint,manifest

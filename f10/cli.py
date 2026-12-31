"""Train F10 with iTransformer, or forecast from observed CSV data."""
import argparse
import json
import torch
from .config import load_config
from .paths import local_path,default_backbone,default_artifact,case_key
from .data import DATASETS,BACKBONES,HORIZONS,native_args,data_provider,set_seed


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('train-backbone','train-prefix','train','predict'))
    parser.add_argument('--dataset',required=True,choices=tuple(DATASETS))
    parser.add_argument('--backbone',choices=BACKBONES,default='iTransformer')
    parser.add_argument('--pred-len','--horizon',dest='horizon',type=int,choices=HORIZONS,default=48)
    parser.add_argument('--data-root');parser.add_argument('--config');parser.add_argument('--backbone-config')
    parser.add_argument('--backbone-checkpoint');parser.add_argument('--prefix-checkpoint');parser.add_argument('--checkpoint')
    parser.add_argument('--output');parser.add_argument('--input-csv')
    parser.add_argument('--start-row',type=int,help='Zero-based row of the first forecast target; defaults to the end of the observed CSV')
    parser.add_argument('--count',type=int,default=1,help='Number of consecutive forecasts')
    parser.add_argument('--stream-offset',type=int,help='Global input-window start index, for CSV excerpts')
    parser.add_argument('--device',default='cuda:0' if torch.cuda.is_available() else 'cpu')
    args=parser.parse_args(argv);torch.set_num_threads(1)
    if args.command=='predict' and not args.input_csv:parser.error('predict requires --input-csv')
    cfg=load_config(args.config,horizon=args.horizon);set_seed(cfg.seed)
    native=native_args(args.dataset,args.data_root,'iTransformer',args.horizon,args.backbone_config)
    from .backbone import FrozenBackbone
    bb_path=local_path(args.backbone_checkpoint or default_backbone(args.dataset,'iTransformer',args.horizon))
    artifact=local_path(args.checkpoint or default_artifact(args.dataset,'iTransformer',args.horizon))
    if args.command=='train-backbone':
        from .backbone_training import train_backbone
        _,result=train_backbone(native,args.output or bb_path.parent,args.device)
    else:
        if args.command=='predict' and args.backbone_checkpoint is None and artifact.is_file():
            meta=torch.load(artifact,map_location='cpu',weights_only=True)['metadata']
            bb_path=local_path(meta['backbone_checkpoint'])
        backbone=FrozenBackbone(native,bb_path,args.device)
        try:
            if args.command=='predict':
                from .predict import predict_csv
                output=args.output or str(local_path('outputs')/case_key(args.dataset,'iTransformer',args.horizon)/'predictions.npy')
                result=predict_csv(native,backbone,cfg,artifact,args.input_csv,output,args.start_row,args.count,args.stream_offset)
            else:
                dataset,_=data_provider(native,'train')
                if args.command=='train-prefix':
                    from .prefix import train_prefix
                    path=local_path(args.output or artifact.parent/'prefix.pt')
                    train_prefix(dataset,backbone,cfg,path,args.dataset,args.device)
                    result=dict(status='complete',prefix=str(path))
                else:
                    from .training import train_adapter
                    _,result=train_adapter(dataset,backbone,cfg,args.output or artifact,args.dataset,args.device,
                        parameter_source=args.config,prefix_path=args.prefix_checkpoint)
        finally:backbone.close()
    print(json.dumps(result,ensure_ascii=False),flush=True)
    return result

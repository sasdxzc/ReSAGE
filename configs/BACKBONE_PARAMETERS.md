# iTransformer parameters

Training uses the original first 20% chronological segment and a scaler fitted on that segment only. Complete train_epochs and save the last epoch; no validation split, early stopping or evaluation. H24/H48/H96, L96.

```json
{
  "common": {
    "seq_len": 96,
    "label_len": 48,
    "embed": "timeF",
    "activation": "gelu",
    "factor": 1,
    "output_attention": false,
    "use_norm": true,
    "class_strategy": "projection",
    "batch_size": 32,
    "learning_rate": 0.0001,
    "train_epochs": 10,
    "num_workers": 0,
    "seed": 2026,
    "backbone_seed": 2026,
    "weight_decay": 0.0,
    "lr_decay": 0.5
  },
  "models": {
    "iTransformer": {
      "d_model": 128,
      "n_heads": 8,
      "e_layers": 2,
      "d_ff": 128,
      "dropout": 0.1
    }
  },
  "dataset_overrides": {
    "iTransformer": {
      "ETTh2": {
        "d_model": 128,
        "n_heads": 8,
        "e_layers": 2,
        "d_ff": 128,
        "dropout": 0.1
      },
      "ETTm1": {
        "d_model": 128,
        "n_heads": 8,
        "e_layers": 2,
        "d_ff": 128,
        "dropout": 0.1
      },
      "Weather": {
        "d_model": 512,
        "n_heads": 8,
        "e_layers": 3,
        "d_ff": 512,
        "dropout": 0.1
      },
      "ECL": {
        "d_model": 512,
        "n_heads": 8,
        "e_layers": 3,
        "d_ff": 512,
        "dropout": 0.1
      },
      "Traffic": {
        "d_model": 512,
        "n_heads": 8,
        "e_layers": 4,
        "d_ff": 512,
        "dropout": 0.1
      }
    }
  }
}
```

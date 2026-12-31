# F10 parameters

Only iTransformer is supported. L96; H24/H48/H96. These parameters control the complete model, train-only prefix fitting and full-H online updates.

```json
{
  "schema": "standalone-F10-parameters-v1",
  "base": {
    "structure_count": 8,
    "dictionary_dim": 20,
    "feature_dim": 40,
    "hidden_dim": 8,
    "history_windows": 4,
    "scale_floor": 0.1,
    "numerical_epsilon": 1e-08,
    "feature_clip": 8.0,
    "shape_clip": 4.0,
    "dictionary_rms_bound": 4.0,
    "reference_ridge": 0.0001,
    "lead_bands": 3,
    "memory_size": 8192,
    "template_match_length": 24,
    "periods": {
      "ETTh2": [
        24,
        168
      ],
      "ETTm1": [
        96,
        672
      ],
      "Weather": [
        144,
        1008
      ],
      "ECL": [
        24,
        168
      ],
      "Traffic": [
        24,
        168
      ]
    },
    "template_periods": {
      "ETTh2": [
        24,
        48,
        168,
        336,
        672,
        1344
      ],
      "ETTm1": [
        24,
        48,
        96,
        168,
        336,
        672,
        1344,
        5376
      ],
      "Weather": [
        24,
        48,
        144,
        168,
        336,
        1008,
        2016,
        8064
      ],
      "ECL": [
        24,
        48,
        168,
        336,
        672,
        1344
      ],
      "Traffic": [
        24,
        48,
        168,
        336,
        672,
        1344
      ]
    },
    "train_prefix_fraction": 0.7,
    "training_stride": 8,
    "training_batch_size": 16,
    "backbone_cache_batch_size": 32,
    "teacher_epochs": 32,
    "training_lr": 0.001,
    "absolute_weight": 1.0,
    "delta_weight": 0.5,
    "model_unit_loss_mix": 0.5,
    "training_grad_clip": 5.0,
    "actor_lr": 0.03,
    "actor_weight_bound": 2.0,
    "actor_gradient_ridge": 0.1,
    "actor_anchor_strength": 0.0001,
    "correction_rms_bound": 3.0,
    "local_memory_horizons": 4.0,
    "local_prior": 1.0,
    "local_lr_boost": 2.0,
    "local_correlation_threshold": 0.9,
    "seed": 2026,
    "online_raw_loss_weight": 0.25
  },
  "representation": {
    "direction_floor": 0.01,
    "state_clip": 12.0
  },
  "parameters": {
    "recent_capacity": 64,
    "phase_bins": 24,
    "state_bins": 4,
    "support_count": 12,
    "lead_segments": 3,
    "environment_bandwidth": 1.0,
    "wave_distance_weight": 0.5,
    "amplitude_distance_weight": 0.25,
    "phase_distance_weight": 0.25,
    "interaction_distance_weight": 0.25,
    "age_weight": 0.05,
    "confidence_penalty": 0.5,
    "novelty_penalty": 0.1,
    "projection_noise_floor": 0.1,
    "minimum_support": 2.0,
    "cosine_floor": 0.1,
    "budget_multiplier": 2.0,
    "budget_tau_cap": 4.0,
    "actor_step": 0.03,
    "actor_anchor": 0.0001,
    "calibration_decay": 0.95,
    "calibration_risk_weight": 0.05,
    "paired_risk_weight": 0.05,
    "extension_weight_bound": 1.0,
    "extension_step": 0.03,
    "extension_rms_bound": 1.0,
    "extension_direction_bound": 4.0,
    "extension_ridge": 0.1,
    "extension_anchor": 0.0001,
    "extension_low_bins": 3,
    "progress_stride": 256,
    "max_training_cache_gib": 32.0
  }
}
```

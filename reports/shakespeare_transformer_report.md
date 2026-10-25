# Experiment Report: `shakespeare_transformer`

## Summary Metrics

- **Status**: `completed`
- **Model**: `transformer` (0.413 MB)
- **Dataset**: `Tiny Shakespeare`
- **Device**: `mps`
- **Final Validation Loss**: `2.6654`
- **Final Validation Accuracy**: `25.60%`
- **Test Accuracy**: `26.64%`
- **Avg Epoch Time**: `5.865s`
- **Avg Throughput**: `350.4 samples/s`
- **Peak RSS Memory**: `401.72 MB`
- **Inference Latency**: `14.454 ms/batch`
- **Recoveries Triggered**: `0`

## Diagnostic Events

- Epoch 1 Batch 5: `Vanishing gradient` on `blocks.0.attention.k_proj.bias`
- Epoch 2 Batch 1: `Vanishing gradient` on `blocks.0.attention.k_proj.bias`
- Epoch 3 Batch 1: `Vanishing gradient` on `blocks.0.attention.k_proj.bias`

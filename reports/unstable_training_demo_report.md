# Experiment Report: `unstable_training_demo`

## Summary Metrics

- **Status**: `completed`
- **Model**: `mlp` (0.156 MB)
- **Dataset**: `UCI Covertype`
- **Device**: `cpu`
- **Final Validation Loss**: `1.0140`
- **Final Validation Accuracy**: `47.85%`
- **Test Accuracy**: `46.09%`
- **Avg Epoch Time**: `0.141s`
- **Avg Throughput**: `30970.4 samples/s`
- **Peak RSS Memory**: `580.86 MB`
- **Inference Latency**: `0.056 ms/batch`
- **Recoveries Triggered**: `1`

## Diagnostic Events

- Epoch 1 Batch 5: `Exploding gradient` on `classifier.weight`
- Epoch 1 Batch 9: `Non-finite gradient` on `blocks.0.0.weight`
- Epoch 2 Batch 22: `Numerical anomaly` on `unknown`
- Epoch 3 Batch 1: `Numerical anomaly` on `unknown`
- Epoch 4 Batch 1: `Numerical anomaly` on `unknown`
- Epoch 5 Batch 1: `Numerical anomaly` on `unknown`

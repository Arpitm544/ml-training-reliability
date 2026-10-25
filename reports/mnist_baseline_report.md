# Experiment Report: `mnist_baseline`

## Summary Metrics

- **Status**: `completed`
- **Model**: `cnn` (0.024 MB)
- **Dataset**: `MNIST`
- **Device**: `mps`
- **Final Validation Loss**: `0.5507`
- **Final Validation Accuracy**: `84.45%`
- **Test Accuracy**: `85.32%`
- **Avg Epoch Time**: `44.815s`
- **Avg Throughput**: `1207.0 samples/s`
- **Peak RSS Memory**: `170.66 MB`
- **Inference Latency**: `1.792 ms/batch`
- **Recoveries Triggered**: `0`

## Diagnostic Events

- Epoch 1 Batch 5: `Vanishing gradient` on `block1.net.0.bias`
- Epoch 2 Batch 4: `Vanishing gradient` on `block2.net.0.bias`
- Epoch 3 Batch 113: `Vanishing gradient` on `block2.net.0.bias`

[← Back to README](../README.md)

# 8. Demo (optional)

Runs inference on the sample clips in `demo/data/` using a trained checkpoint:

```bash
python demo_run.py --conf demo_config.yml
python demo_show.py --conf demo_config.yml   # visualize inputs and predictions
```

`demo_config.yml` points `checkpoint_folder` at a specific trained model (`./logs/LoRA_rank8/multimodal/MT-nvidiaVideoEnc-nvidiaAudioEnc` by default) — update it to match a checkpoint you actually trained, and set `optimize: true` if you additionally installed `onnxruntime-gpu`/`tensorrt-cu12` and want ONNX/TensorRT-optimized inference.

---
Previous: [7. Visualize results (TensorBoard)](07-tensorboard.md) · Next: [9. RAVDESS](09-ravdess.md)

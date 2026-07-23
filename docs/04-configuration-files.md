[← Back to README](../README.md)

# 4. Configuration files

Main configuration files in `conf/` (the ones passed to `--conf`) follow the pattern `<modality>_<task>_<technique>.yml`:
- **modality**: `audio`, `video`, or `multimodal` (audio + video)
- **task**: `MT` (multitask: emotion + gender), `emo` (single-task emotion), `gen` (single-task gender)
- **technique**: `freeze` (encoders frozen), `LoRA_rank8`/`LoRA_rank16`, `VPT_shallow`/`VPT_deep`

Each main file sets `data_folder`, `checkpoint_folder`, `model_class` (`models.multitask.MultiTask` or `models.single_tasks.SingleTask`), `audio_class`/`video_class`, and `config_path` pointing to the corresponding sub configuration under `conf/emotion/`, `conf/gender/` or `conf/multitask/`, which holds the actual hyperparameters (preprocessing, optimizer, scheduler, PEFT settings, PyTorch Lightning trainer/callbacks).

---
Previous: [3. Prepare the data](03-prepare-data.md) · Next: [5. Train](05-train.md)

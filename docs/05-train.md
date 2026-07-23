[← Back to README](../README.md)

# 5. Train

Run from the project root, passing the **filename** of a main configuration file (as found directly under `conf/`):

```bash
python train.py --conf multimodal_MT_freeze.yml
```

Add `--kfold N` to train/evaluate on a specific fold (requires the fold's CSVs to already exist, see [3.2](03-prepare-data.md#32-train--validation--test-split-required)). Training automatically resumes from the latest matching checkpoint in `checkpoint_folder`, if any, and runs the test phase (on the best checkpoint by validation loss) right after training completes.

---
Previous: [4. Configuration files](04-configuration-files.md) · Next: [6. Test](06-test.md)

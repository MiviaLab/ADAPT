import torchvision
try:
    import torchvision.transforms.functional_tensor as F_t
except ImportError:
    # Backward compatibility fix (see train.py)
    import sys
    import torchvision.transforms.functional as F_t
    sys.modules["torchvision.transforms.functional_tensor"] = F_t

'''
Zero-shot evaluation on RAVDESS of a model trained on CREMA-D (no RAVDESS sample is used for training).

- Emotion: the CREMA-D model has 6 output classes (ANG, DIS, FEA, HAP, NEU, SAD), which in RavdessDataset have the
  same indices as in CremaDataset. Only the RAVDESS clips of these 6 emotions are evaluated: CAL and SUR are excluded,
  since the model cannot predict them.
- Gender: evaluated on all the clips of the selected actors (CAL and SUR included).

Two evaluation sets:
- "test": the RAVDESS test split (datasets/datasets/RAVDESS/test.csv), comparable with the models trained/fine-tuned on RAVDESS;
- "all":  all the 24 RAVDESS actors (none of them is seen by the CREMA-D model).

Usage (from the project root):
    python zero_shot_ravdess.py --conf multimodal_MT_LoRA_rank8.yml --checkpoint_folder ./logs/CREMA-D/LoRA_rank8 --split test all
'''

from models.audio_models import *
from models.video_models import *
from datasets.CremaDataset import CremaDataset
from datasets.RavdessDataset import RavdessDataset, PATH_RAVDESS
from torch.utils.data import DataLoader
from utils.misc import get_root_path, find_files, Tasks
from utils.yaml_loader import YAMLLoader
import torchmetrics.classification as c_metrics
import lightning as pl
import pandas as pd
import numpy as np
import argparse, json, os, re, warnings

warnings.filterwarnings("ignore", category=Warning)

parser = argparse.ArgumentParser(description="Zero-shot evaluation on RAVDESS of a CREMA-D model.")
parser.add_argument("--conf", type=str, required=True, help="CREMA-D main configuration file (e.g. multimodal_MT_LoRA_rank8.yml)")
parser.add_argument("--checkpoint_folder", type=str, default=None, help="folder of the CREMA-D run: the checkpoint with the lowest val loss is used")
parser.add_argument("--ckpt", type=str, default=None, help="explicit checkpoint (overrides --checkpoint_folder)")
parser.add_argument("--split", type=str, nargs="+", default=["test", "all"], choices=["test", "all"])
parser.add_argument("--batch_size", type=int, default=8)
parser.add_argument("--num_workers", type=int, default=8)
parser.add_argument("--out_dir", type=str, default="./logs/RAVDESS_zeroshot")
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()
print(f"[zero_shot] args: {vars(args)}")
pl.seed_everything(args.seed, workers=True)

# ------------------------------- Model (CREMA-D, 6 emotion classes) -------------------------------
loader = YAMLLoader(config_path=os.path.join(get_root_path(), 'conf', args.conf))
settings = loader.get_settings()
config_path = settings.pop('config_path')
task = settings.pop("task")
for k in ("data_folder", "checkpoint_folder"):
    settings.pop(k)
single_task = 'SingleTask' in settings['model_class']
if single_task:
    task = getattr(Tasks, task.upper())
settings = loader.convert_to_obj(params=settings)
if settings['data_class'] is not CremaDataset:
    raise ValueError(f"{args.conf} is not a CREMA-D configuration (data_class: {settings['data_class']})")
model = settings['model_class'](video=settings['video_class'], audio=settings['audio_class'], config_path=config_path,
                                task_type=task, dataset=CremaDataset)

if args.ckpt:
    ckpt = args.ckpt
else:
    if not args.checkpoint_folder:
        raise ValueError("specify --ckpt or --checkpoint_folder")
    candidates = [c for c in find_files(args.checkpoint_folder, ".ckpt") if re.search(r"loss=([0-9]*\.?[0-9]+)\.ckpt$", c)]
    if not candidates:
        raise FileNotFoundError(f"no checkpoint with a val loss in its name in {args.checkpoint_folder}")
    ckpt = min(candidates, key=lambda c: float(re.search(r"loss=([0-9]*\.?[0-9]+)\.ckpt$", c).group(1)))
print(f"[zero_shot] CREMA-D checkpoint: {ckpt}")
state = torch.load(ckpt, map_location="cpu", weights_only=False)["state_dict"]
missing, unexpected = model.load_state_dict(state, strict=False)
print(f"[zero_shot] weights loaded | missing: {len(missing)} {missing[:5]} | unexpected: {len(unexpected)} {unexpected[:5]}")
if missing or unexpected:
    raise RuntimeError("the checkpoint does not match the model built from the configuration file")
device = "cuda" if torch.cuda.is_available() else "cpu"
model = model.to(device).eval()

# ------------------------------- RAVDESS data -------------------------------
# Same preprocessing as the CREMA-D model (the sub configuration of the CREMA-D run is used)
train_settings = YAMLLoader(config_path=config_path, key="train").get_settings()
face_folder = os.path.join(PATH_RAVDESS, "face_pickle") if train_settings["face_crop"] else None
num_emo = len(CremaDataset.emotion_labels)
id2emo = {v: k for k, v in CremaDataset.emotion_labels.items()}
id2gen = {v: k for k, v in CremaDataset.gender_labels.items()}
assert all(RavdessDataset.emotion_labels[k] == v for k, v in CremaDataset.emotion_labels.items()), "emotion indices are not aligned"

# the path is part of the name, so that runs with checkpoints of the same name (e.g. different seeds) do not overwrite each other
ckpt_tag = re.sub(r"[^A-Za-z0-9=._-]", "_", re.sub(r"\.ckpt$", "", ckpt.replace("./logs/", "").replace("/", "__")))
run_name = f"{os.path.splitext(os.path.basename(args.conf))[0]}__{ckpt_tag}"
os.makedirs(args.out_dir, exist_ok=True)
summary = {}

for split in args.split:
    dataset = RavdessDataset(model.encoders_name, root=PATH_RAVDESS, role="test" if split == "test" else None,
                             face_folder=face_folder, config_path=config_path)
    loader_ = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    emo_true, emo_pred, gen_true, gen_pred, names = [], [], [], [], []
    with torch.no_grad():
        for i, (x_video, x_audio, (emotion, _, gender)) in enumerate(loader_):
            x_video = x_video.to(device) if model.video_encoder else None
            x_audio = x_audio.to(device) if model.audio_encoder else None
            logits = model(x_video, x_audio)
            emo_logits = logits if single_task else logits['emotion'] # a Single-Task model (emotion) has no gender head
            emo_pred.append(emo_logits.argmax(dim=-1).cpu())
            if not single_task:
                gen_pred.append(logits['gender'].argmax(dim=-1).cpu())
            emo_true.append(emotion)
            gen_true.append(gender)
            if i % 20 == 0:
                print(f"[zero_shot][{split}] batch {i + 1}/{len(loader_)}", flush=True)
    emo_true, emo_pred = torch.cat(emo_true), torch.cat(emo_pred)
    gen_true = torch.cat(gen_true)

    # Emotion: only the 6 emotions shared with CREMA-D
    shared = emo_true < num_emo
    et, ep = emo_true[shared], emo_pred[shared]
    print(f"[zero_shot][{split}] clips: {len(emo_true)} | with a shared emotion: {int(shared.sum())} "
          f"(excluded CAL/SUR: {int((~shared).sum())}) | actors: {sorted({dataset._get_actor_from_filename(f) for f in dataset.filename_list})}")

    m = lambda avg: dict(task="multiclass", num_classes=num_emo, average=avg)
    res = {
        "num_clips_emotion": int(shared.sum()),
        "num_clips_gender": int(len(gen_true)),
        "emo_accuracy": c_metrics.Accuracy(**m("micro"))(ep, et).item(),
        "emo_UAR": c_metrics.Recall(**m("macro"))(ep, et).item(),
        "emo_WAR": c_metrics.Recall(**m("weighted"))(ep, et).item(),
        "emo_f1_macro": c_metrics.F1Score(**m("macro"))(ep, et).item(),
        "emo_precision_macro": c_metrics.Precision(**m("macro"))(ep, et).item(),
        "emo_recall_per_class": {id2emo[c]: float(((ep == c) & (et == c)).sum() / max(int((et == c).sum()), 1)) for c in range(num_emo)},
    }
    if not single_task:
        gen_pred = torch.cat(gen_pred)
        res.update({
            "gen_accuracy": c_metrics.BinaryAccuracy()(gen_pred, gen_true).item(),
            "gen_f1": c_metrics.BinaryF1Score()(gen_pred, gen_true).item(),
            # gender metrics averaged over the 2 classes (binary torchmetrics would ignore `average`)
            "gen_f1_macro": c_metrics.F1Score(task="multiclass", num_classes=2, average="macro")(gen_pred, gen_true).item(),
            "gen_UAR": c_metrics.Recall(task="multiclass", num_classes=2, average="macro")(gen_pred, gen_true).item(),
            "gen_WAR": c_metrics.Recall(task="multiclass", num_classes=2, average="weighted")(gen_pred, gen_true).item(),
        })
    cm = c_metrics.MulticlassConfusionMatrix(num_classes=num_emo)(ep, et).numpy()
    cm_df = pd.DataFrame(cm, index=[f"true_{id2emo[c]}" for c in range(num_emo)], columns=[f"pred_{id2emo[c]}" for c in range(num_emo)])
    # how the excluded RAVDESS emotions (CAL, SUR) are mapped onto the CREMA-D classes (qualitative, not in the metrics)
    id2rav = {v: k for k, v in RavdessDataset.emotion_labels.items()}
    excluded = {id2rav[int(c)]: {id2emo[int(p)]: int(((emo_true == c) & (emo_pred == p)).sum()) for p in range(num_emo)}
                for c in torch.unique(emo_true[~shared])}
    res["excluded_emotions_predicted_as"] = excluded
    summary[split] = res

    print(f"[zero_shot][{split}] EMOTION (6 shared classes): acc {res['emo_accuracy']:.4f} | UAR {res['emo_UAR']:.4f} | "
          f"WAR {res['emo_WAR']:.4f} | F1 macro {res['emo_f1_macro']:.4f}")
    print(f"[zero_shot][{split}] per-class recall: { {k: round(v, 3) for k, v in res['emo_recall_per_class'].items()} }")
    if not single_task:
        print(f"[zero_shot][{split}] GENDER: acc {res['gen_accuracy']:.4f} | F1 macro {res['gen_f1_macro']:.4f} | "
              f"UAR {res['gen_UAR']:.4f} | WAR {res['gen_WAR']:.4f} | F1 (Female) {res['gen_f1']:.4f}")
    print(f"[zero_shot][{split}] confusion matrix (rows: true, cols: predicted):\n{cm_df.to_string()}")
    print(f"[zero_shot][{split}] excluded emotions predicted as: {excluded}")
    cm_df.to_csv(os.path.join(args.out_dir, f"{run_name}__{split}_confusion.csv"))

out = os.path.join(args.out_dir, f"{run_name}.json")
with open(out, "w") as f:
    json.dump({"conf": args.conf, "ckpt": ckpt, "results": summary}, f, indent=2)
print(f"[zero_shot] results saved in {out}")

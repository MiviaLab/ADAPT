import os
import numpy as np
import pandas as pd
import torchaudio
import cv2


####### DATA SPLIT #######

def cremaD_split(dataset_path, train_ratio=0.7, val_ratio=0.2, seed=42):
    '''
    Splits the CREMA-D dataset into train/val/test CSV files consumed by
    datasets.CremaDataset.CremaDataset (columns: Filename, ActorID, Sex, Emotion).

    The split is performed at the actor (speaker) level, so that all clips of a
    given actor end up in the same subset and never leak across train/val/test.
    No audio/video file is copied: train.py/test.py read AudioWAV/VideoFlash
    directly from dataset_path and use the CSV only to select which files belong
    to which subset.

    Args:
        dataset_path (str): path to the CREMA-D root folder (containing
            VideoDemographics.csv, summaryTable.csv, AudioWAV/, VideoFlash/).
        train_ratio (float): fraction of actors assigned to the train split.
        val_ratio (float): fraction of actors assigned to the val split
            (the remaining actors form the test split).
        seed (int): seed used to shuffle actors before splitting, for reproducibility.
    '''
    demographics_path = os.path.join(dataset_path, "VideoDemographics.csv")
    emotions_path = os.path.join(dataset_path, "summaryTable.csv")

    demographics = pd.read_csv(demographics_path, header=0)

    emotions = pd.read_csv(emotions_path, header=0)[["FileName"]].copy()
    emotions["ActorID"] = emotions["FileName"].str[:4].astype(int)
    emotions["Emotion"] = emotions["FileName"].str.split("_").str[2]
    emotions = emotions.rename(columns={"FileName": "Filename"})
    emotions = emotions.merge(demographics[["ActorID", "Sex"]], on="ActorID", how="left")

    return _actor_level_split(emotions, demographics["ActorID"], dataset_path, train_ratio, val_ratio, seed)


def _actor_level_split(annotations, actor_ids, dataset_path, train_ratio, val_ratio, seed):
    '''
    Actor-level split shared by all the datasets, so that the same procedure is applied to each of them.

    Args:
        annotations (pd.DataFrame): one row per clip, with columns Filename, ActorID, Sex, Emotion.
        actor_ids (pd.Series): the actor IDs of the dataset (one per actor).
        dataset_path (str): folder where train.csv, val.csv and test.csv are written.
        train_ratio, val_ratio, seed: see cremaD_split.
    '''
    # Shuffle actors (not clips) so that whole actors are assigned to a single split
    actor_ids = actor_ids.sample(frac=1, random_state=seed).tolist()
    num_actors = len(actor_ids)
    num_train = int(num_actors * train_ratio)
    num_val = int(num_actors * val_ratio)

    actor_splits = {
        "train": set(actor_ids[:num_train]),
        "val": set(actor_ids[num_train:num_train + num_val]),
        "test": set(actor_ids[num_train + num_val:]),
    }

    print(f"Actors -> train: {len(actor_splits['train'])}, val: {len(actor_splits['val'])}, "
          f"test: {len(actor_splits['test'])} - Total: {num_actors}")

    result = {}
    for role, actors in actor_splits.items():
        df = annotations[annotations["ActorID"].isin(actors)][["Filename", "ActorID", "Sex", "Emotion"]]
        out_path = os.path.join(dataset_path, f"{role}.csv")
        df.to_csv(out_path, index=False)
        print(f"[{role}] {len(df)} samples -> {out_path}")
        result[role] = df

    _check_split(result, num_clips=len(annotations))
    return result


def _check_split(result, num_clips):
    '''Debug checks/prints on a generated split: actor overlap, coverage, gender and emotion distribution.'''
    roles = list(result)
    for i, r1 in enumerate(roles):
        for r2 in roles[i + 1:]:
            overlap = set(result[r1]["ActorID"]) & set(result[r2]["ActorID"])
            print(f"[check] actor overlap {r1}/{r2}: {sorted(overlap) if overlap else 'none'}")

    total = sum(len(df) for df in result.values())
    print(f"[check] clips assigned: {total}/{num_clips}" + ("" if total == num_clips else "  <-- WARNING: some clips are not assigned"))

    for role, df in result.items():
        actors = df.drop_duplicates("ActorID")
        sex_actors = actors["Sex"].value_counts().to_dict()
        print(f"[check][{role}] actors: {sorted(actors['ActorID'].tolist())}")
        print(f"[check][{role}] actors per sex: {sex_actors} | clips per sex: {df['Sex'].value_counts().to_dict()}")
        print(f"[check][{role}] clips per emotion: {dict(sorted(df['Emotion'].value_counts().to_dict().items()))}")
        if len(sex_actors) < 2:
            print(f"[check][{role}] WARNING: only one sex in this split -> gender metrics on it are not meaningful")


def ravdess_split(dataset_path, train_ratio=0.7, val_ratio=0.2, seed=42):
    '''
    Splits RAVDESS (speech, audio-video) into train/val/test CSV files consumed by
    datasets.RavdessDataset.RavdessDataset (columns: Filename, ActorID, Sex, Emotion),
    with exactly the same actor-level procedure used by cremaD_split.

    RAVDESS has no annotation files: labels are parsed from the filenames of the
    audio-video clips in <dataset_path>/Video (01-01-EE-II-SS-RR-AA.mp4). Only clips
    with both the video and the audio (03-01-...wav) file are kept.
    '''
    from datasets.RavdessDataset import parse_ravdess_filename

    video_dir = os.path.join(dataset_path, "Video")
    audio_dir = os.path.join(dataset_path, "Audio")

    rows, skipped = [], []
    for f in sorted(os.listdir(video_dir)):
        if not f.endswith(".mp4"):
            continue
        info = parse_ravdess_filename(f)
        filename = f[:-len(".mp4")]
        if info["modality"] != "01" or info["vocal_channel"] != "01":
            skipped.append(f) # not an audio-video speech clip
            continue
        if not os.path.exists(os.path.join(audio_dir, "03" + filename[2:] + ".wav")):
            skipped.append(f) # no audio counterpart
            continue
        rows.append({"Filename": filename, "ActorID": info["actor"], "Sex": info["sex"], "Emotion": info["emotion"]})

    annotations = pd.DataFrame(rows, columns=["Filename", "ActorID", "Sex", "Emotion"])
    print(f"RAVDESS clips: {len(annotations)} kept, {len(skipped)} skipped {skipped[:5]}")
    if annotations.empty:
        raise RuntimeError(f"No audio-video clip with its audio counterpart found in {video_dir} / {audio_dir}: run utils.prepare_ravdess first")

    # sorted actor IDs, as in VideoDemographics.csv for CREMA-D
    actor_ids = pd.Series(sorted(annotations["ActorID"].unique()), name="ActorID")
    return _actor_level_split(annotations, actor_ids, dataset_path, train_ratio, val_ratio, seed)



def ravdess_kfold(dataset_path, n_folds=5, n_val_actors=2, seed=42):
    '''
    Actor-level k-fold cross-validation of RAVDESS: every actor is in the test set of exactly one fold.
    Male and female actors are shuffled and dealt to the folds separately, so that each test set contains both sexes.
    The validation set has n_val_actors actors (half male, half female) taken from the remaining ones.
    Starts from train.csv + val.csv + test.csv and writes <dataset_path>/kfold/kfold_<k>/{train,val,test}.csv.
    '''
    annotations = pd.concat([pd.read_csv(os.path.join(dataset_path, f"{r}.csv")) for r in ("train", "val", "test")], ignore_index=True)
    actors = annotations.drop_duplicates("ActorID")
    rng = np.random.RandomState(seed)
    males = rng.permutation(actors[actors["Sex"] == "Male"]["ActorID"].to_numpy()).tolist()
    females = rng.permutation(actors[actors["Sex"] == "Female"]["ActorID"].to_numpy()).tolist()
    # the sequence of the females continues from the last fold of the males, so that the test sets have similar sizes
    dealt = males + females
    test_folds = [dealt[i::n_folds] for i in range(n_folds)]

    results = {}
    for k, test in enumerate(test_folds):
        rest = [a for a in dealt if a not in test]
        rest_m = [a for a in males if a in rest]
        rest_f = [a for a in females if a in rest]
        val = rest_m[:n_val_actors // 2] + rest_f[:n_val_actors - n_val_actors // 2]
        train = [a for a in rest if a not in val]
        folder = os.path.join(dataset_path, "kfold", f"kfold_{k}")
        os.makedirs(folder, exist_ok=True)
        result = {}
        for role, ids in (("train", train), ("val", val), ("test", test)):
            df = annotations[annotations["ActorID"].isin(ids)][["Filename", "ActorID", "Sex", "Emotion"]]
            df.to_csv(os.path.join(folder, f"{role}.csv"), index=False)
            result[role] = df
        print(f"[fold {k}] actors -> train: {len(train)}, val: {sorted(val)}, test: {sorted(test)}")
        _check_split(result, num_clips=len(annotations))
        results[k] = result
    tested = sorted(a for t in test_folds for a in t)
    print(f"[check] every actor is tested exactly once: {tested == sorted(dealt)}")
    return results


####### DATASET ANALYSES #######
def min_max_audio_duration(path):
    audio_shapes = []
    file_names = []
    
    for filename in os.listdir(path):
        file_path = os.path.join(path, filename)
        
        if filename.endswith(('.wav', '.mp3', '.flac', '.ogg')):
            waveform, sample_rate = torchaudio.load(file_path)
            audio_shapes.append(waveform.shape)
            file_names.append(filename)
    
    min_index = min(range(len(audio_shapes)), key=lambda i: audio_shapes[i][1])
    max_index = max(range(len(audio_shapes)), key=lambda i: audio_shapes[i][1])
    
    min_shape = audio_shapes[min_index]
    max_shape = audio_shapes[max_index]
    
    min_file = file_names[min_index]
    max_file = file_names[max_index]
    
    return (min_file, min_shape), (max_file, max_shape), sample_rate



def min_max_video_duration(path):
    video_durations = []
    file_names = []

    for filename in os.listdir(path):
        file_path = os.path.join(path, filename)
        
        if filename.endswith(('.mp4', '.avi', '.mov', '.mkv', '.flv')):
            cap = cv2.VideoCapture(file_path)
            if not cap.isOpened():
                print(f"Could not open video file {filename}")
                continue
            
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            duration = frame_count / fps if fps != 0 else 0  
            video_durations.append(duration)
            file_names.append(filename)
            
            cap.release()
    
    min_index = min(range(len(video_durations)), key=lambda i: video_durations[i])
    max_index = max(range(len(video_durations)), key=lambda i: video_durations[i])
    
    min_duration = video_durations[min_index]
    max_duration = video_durations[max_index]
    
    min_file = file_names[min_index]
    max_file = file_names[max_index]
    
    return (min_file, min_duration), (max_file, max_duration)






if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Split CREMA-D or RAVDESS into train/val/test CSV files (actor-level split).")
    parser.add_argument("--dataset", type=str, choices=["cremad", "ravdess"], default="cremad")
    parser.add_argument("--dataset_path", type=str, default=None,
                        help="Path to the dataset root folder (default: datasets/datasets/CREMA-D or datasets/datasets/RAVDESS). "
                             "CREMA-D: contains VideoDemographics.csv, summaryTable.csv, AudioWAV/, VideoFlash/. RAVDESS: contains Video/, Audio/.")
    parser.add_argument("--train_ratio", type=float, default=0.7)
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--kfold", type=int, default=None, help="RAVDESS only: number of actor-level folds (written in kfold/kfold_<k>)")
    args = parser.parse_args()

    print(f"Dataset: {args.dataset} | train_ratio: {args.train_ratio} | val_ratio: {args.val_ratio} | seed: {args.seed}")
    if args.kfold:
        ravdess_kfold(args.dataset_path or os.path.join("datasets", "datasets", "RAVDESS"), args.kfold, seed=args.seed)
    elif args.dataset == "cremad":
        cremaD_split(args.dataset_path or os.path.join("datasets", "datasets", "CREMA-D"), args.train_ratio, args.val_ratio, args.seed)
    else:
        ravdess_split(args.dataset_path or os.path.join("datasets", "datasets", "RAVDESS"), args.train_ratio, args.val_ratio, args.seed)

    # ----- Dataset analysis utilities (optional, run manually if needed) -----
    # path = './datasets/datasets/CREMA-D/AudioWAV'
    # min_data, max_data, sr = min_max_audio_duration(path)
    # print(f"Min duration file: {min_data[0]}, Shape: {min_data[1]} -> {min_data[1][1]/sr} s")
    # print(f"Max duration file: {max_data[0]}, Shape: {max_data[1]} -> {max_data[1][1]/sr} s")
    #
    # path = "datasets/datasets/CREMA-D/VideoFlash"
    # min_data, max_data = min_max_video_duration(path)
    # print(f"Min duration file: {min_data[0]}, duration: {min_data[1]} s")
    # print(f"Max duration file: {max_data[0]}, duration: {max_data[1]} s")
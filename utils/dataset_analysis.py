import os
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

    # Shuffle actors (not clips) so that whole actors are assigned to a single split
    actor_ids = demographics["ActorID"].sample(frac=1, random_state=seed).tolist()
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
        df = emotions[emotions["ActorID"].isin(actors)][["Filename", "ActorID", "Sex", "Emotion"]]
        out_path = os.path.join(dataset_path, f"{role}.csv")
        df.to_csv(out_path, index=False)
        print(f"[{role}] {len(df)} samples -> {out_path}")
        result[role] = df

    return result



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

    parser = argparse.ArgumentParser(description="Split CREMA-D into train/val/test CSV files (actor-level split).")
    parser.add_argument("--dataset_path", type=str, default=os.path.join("datasets", "datasets", "CREMA-D"),
                        help="Path to the CREMA-D root folder (contains VideoDemographics.csv, summaryTable.csv, AudioWAV/, VideoFlash/).")
    parser.add_argument("--train_ratio", type=float, default=0.7)
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cremaD_split(args.dataset_path, args.train_ratio, args.val_ratio, args.seed)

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
import time
import os
import cv2
import torchaudio
import pandas as pd
from datasets.CremaDataset import CremaDataset, PATH

'''
RAVDESS (Ryerson Audio-Visual Database of Emotional Speech and Song), speech only.
Prepared with `python -m utils.prepare_ravdess` (download) and `python -m utils.dataset_analysis --dataset ravdess` (split).

Layout:
    RAVDESS/
    ├── Video/        01-01-EE-II-SS-RR-AA.mp4  (audio-video files)
    ├── Audio/        03-01-EE-II-SS-RR-AA.wav  (audio-only files, 48 kHz)
    ├── face_pickle/  01-01-EE-II-SS-RR-AA.pkl  (S3FD bounding boxes, one per decoded frame)
    └── train.csv, val.csv, test.csv           (columns: Filename, ActorID, Sex, Emotion)

Filename convention: Modality-VocalChannel-Emotion-Intensity-Statement-Repetition-Actor.
The "Filename" used everywhere (CSV, face pickles) is the audio-video one (modality 01);
the corresponding audio file is obtained by replacing the modality code with 03.
'''

PATH_RAVDESS = os.path.join(PATH, "RAVDESS")

# RAVDESS emotion code -> label name (CREMA-D-like abbreviations)
RAVDESS_EMOTION_CODES = {
    "01": "NEU",
    "02": "CAL",
    "03": "HAP",
    "04": "SAD",
    "05": "ANG",
    "06": "FEA",
    "07": "DIS",
    "08": "SUR",
}


def parse_ravdess_filename(filename : str) -> dict:
    '''Parses a RAVDESS filename (with or without extension) into its fields.'''
    fields = os.path.splitext(os.path.basename(filename))[0].split("-")
    if len(fields) != 7:
        raise ValueError(f"Invalid RAVDESS filename: {filename}")
    actor = int(fields[6])
    return {
        "modality": fields[0],
        "vocal_channel": fields[1],
        "emotion": RAVDESS_EMOTION_CODES[fields[2]],
        "intensity": fields[3],
        "statement": fields[4],
        "repetition": fields[5],
        "actor": actor,
        "sex": "Male" if actor % 2 == 1 else "Female", # odd-numbered actors are male, even-numbered actors are female
    }


class RavdessDataset(CremaDataset):

    VIDEO_FOLDER = "Video"
    AUDIO_FOLDER = "Audio"
    VIDEO_EXT = ".mp4"
    AUDIO_EXT = ".wav"

    # The six emotions shared with CREMA-D keep the same indices as in CremaDataset.emotion_labels,
    # so that a CREMA-D model can be evaluated on RAVDESS (zero-shot) on the common classes.
    emotion_labels = { #emotion:int_label
        "ANG":0,
        "DIS":1,
        "FEA":2,
        "HAP":3,
        "NEU":4,
        "SAD":5,
        "CAL":6,
        "SUR":7,
    }

    gender_labels = { #gender:int_label
        "Male":0,
        "Female":1
    }

    def __init__(self, models : tuple, root : str = PATH_RAVDESS, role : str = None, green_screen : bool = False, **kwargs):
        '''
        Same arguments as CremaDataset. RAVDESS has a plain background, so the green screen
        replacement is always disabled.
        '''
        if green_screen:
            print("[RavdessDataset] WARNING: green screen replacement is not applicable to RAVDESS -> disabled")
        super().__init__(models, root=root, role=role, green_screen=False, **kwargs)


    def _read_all_annotations(self):
        '''Builds the labels of the whole dataset from the video filenames (RAVDESS has no annotation files).'''
        video_dir = os.path.join(self.root, self.VIDEO_FOLDER)
        rows = []
        for f in sorted(os.listdir(video_dir)):
            if not f.endswith(self.VIDEO_EXT):
                continue
            info = parse_ravdess_filename(f)
            rows.append({"Filename": f[:-len(self.VIDEO_EXT)], "ActorID": info["actor"], "Sex": info["sex"], "Emotion": info["emotion"]})
        df = pd.DataFrame(rows, columns=["Filename", "ActorID", "Sex", "Emotion"])
        df["Sex"] = df["Sex"].replace(self.gender_labels)
        df["Emotion"] = df["Emotion"].replace(self.emotion_labels)
        self.demografics_dict = {row["ActorID"]: {"gender": row["Sex"], "age": 0} for _, row in df.iterrows()}
        self.emotion_dict = {row["Filename"]: row["Emotion"] for _, row in df.iterrows()}
        self.filename_list = df["Filename"].tolist()
        return df


    def _audio_path(self, filename):
        # 01-01-...(audio-video) -> 03-01-...(audio-only)
        return os.path.join(self.root, self.AUDIO_FOLDER, "03" + filename[2:] + self.AUDIO_EXT)


    def _load_audio(self, filename):
        # 5 of the 1440 RAVDESS speech files are stereo (CREMA-D is all mono): they are down-mixed to mono
        # (mean of the channels), otherwise the batch collation fails ([1, T] vs [2, T])
        waveform, sr = torchaudio.load(self._audio_path(filename), normalize=True)   # waveform (channel, time)
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        waveform = self.audio_preprocesser.resample_audio(waveform, sr)
        waveform = self.audio_preprocesser.fix_audio_length(waveform)
        return self.audio_preprocesser.load_audio_from_model(waveform)


    def _get_actor_from_filename(self, filename):
        return int(filename.split("-")[-1])


    def _read_sampled_frames(self, filename):
        '''
        RAVDESS videos are 1280x720 (~110 frames): decoding and keeping all the frames in memory, as done for CREMA-D,
        is ~7x more expensive. When the face bounding boxes are available, their number is the number of frames
        decoded by the face detector, so only the sampled frames are retrieved (the others are only grabbed).
        '''
        if not self.face_dict:
            return super()._read_sampled_frames(filename)

        total_frames = len(self.face_dict[filename])
        _, indices = self.video_preprocesser.uniform_sampling(list(range(total_frames)))
        wanted = set(indices.tolist())

        # the decoding is retried: on the shared file system a read occasionally returns no frames (transient I/O error)
        for attempt in range(5):
            cap = cv2.VideoCapture(self._video_path(filename))
            frames, i = [], 0
            while True:
                if not cap.grab():
                    break
                if i in wanted:
                    ret, frame = cap.retrieve()
                    if not ret:
                        break
                    frames.append(frame)
                i += 1
            cap.release()
            if i == total_frames and len(frames) == len(indices):
                break
            print(f"Warning: {filename}: decoded {i}/{total_frames} frames (attempt {attempt + 1}/5), retrying", flush=True)
            time.sleep(5)

        if i != total_frames or len(frames) != len(indices):
            raise RuntimeError(f"{filename}: decoded {i} frames (expected {total_frames} from the face pickle), "
                               f"retrieved {len(frames)}/{len(indices)} sampled frames")
        return frames, indices

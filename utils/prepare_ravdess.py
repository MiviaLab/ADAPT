import os
import json
import hashlib
import zipfile
import argparse
import urllib.request
from collections import Counter

'''
Downloads RAVDESS (speech only) from Zenodo and organizes it in the layout expected by
datasets.RavdessDataset.RavdessDataset:

    <dataset_path>/
    ├── Video/   01-01-EE-II-SS-RR-AA.mp4   (audio-video files, from Video_Speech_Actor_XX.zip)
    └── Audio/   03-01-EE-II-SS-RR-AA.wav   (audio-only files, from Audio_Speech_Actors_01-24.zip)

The video-only files (02-01-*.mp4) contained in the Video_Speech zips are discarded.
Song recordings are not used.

Filename convention: Modality-VocalChannel-Emotion-Intensity-Statement-Repetition-Actor
    Modality: 01 = audio-video, 02 = video-only, 03 = audio-only
    VocalChannel: 01 = speech, 02 = song
'''

ZENODO_RECORD = "https://zenodo.org/api/records/1188976"
NUM_ACTORS = 24
CLIPS_PER_ACTOR = 60 # 8 emotions: neutral (1 intensity) + 7 x 2 intensities = 15, x 2 statements x 2 repetitions


def log(msg):
    print(f"[prepare_ravdess] {msg}", flush=True)


def md5sum(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def get_file_list():
    with urllib.request.urlopen(ZENODO_RECORD) as r:
        record = json.load(r)
    files = {f["key"]: f for f in record["files"]}
    wanted = [f"Video_Speech_Actor_{a:02d}.zip" for a in range(1, NUM_ACTORS + 1)] + ["Audio_Speech_Actors_01-24.zip"]
    missing = [w for w in wanted if w not in files]
    if missing:
        raise RuntimeError(f"Files not found in the Zenodo record: {missing}")
    log(f"Zenodo record contains {len(files)} files, {len(wanted)} needed (speech only)")
    return [files[w] for w in wanted]


def download(file_info, zip_dir):
    name = file_info["key"]
    out_path = os.path.join(zip_dir, name)
    expected_md5 = file_info["checksum"].split(":")[-1]

    if os.path.exists(out_path) and os.path.getsize(out_path) == file_info["size"] and md5sum(out_path) == expected_md5:
        log(f"{name}: already downloaded, md5 OK -> skip")
        return out_path

    log(f"{name}: downloading {file_info['size'] / 1e6:.0f} MB ...")
    tmp_path = out_path + ".part"
    urllib.request.urlretrieve(file_info["links"]["self"], tmp_path)
    got_md5 = md5sum(tmp_path)
    if got_md5 != expected_md5:
        raise RuntimeError(f"{name}: md5 mismatch (expected {expected_md5}, got {got_md5})")
    os.replace(tmp_path, out_path)
    log(f"{name}: downloaded, md5 OK")
    return out_path


def extract(zip_path, out_dir, prefix, ext):
    '''Extracts only the members whose basename starts with `prefix` and ends with `ext`, flattening the folders.'''
    extracted, skipped = 0, 0
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.infolist():
            base = os.path.basename(member.filename)
            if member.is_dir() or not base:
                continue
            if not (base.startswith(prefix) and base.endswith(ext)):
                skipped += 1
                continue
            target = os.path.join(out_dir, base)
            if not (os.path.exists(target) and os.path.getsize(target) == member.file_size):
                with zf.open(member) as src, open(target, "wb") as dst:
                    dst.write(src.read())
            extracted += 1
    log(f"{os.path.basename(zip_path)}: {extracted} '{prefix}*{ext}' files extracted, {skipped} other files ignored")
    return extracted


def verify(dataset_path):
    '''Checks that every audio-video clip has its audio counterpart and that the per-actor/per-emotion counts are the expected ones.'''
    video_dir = os.path.join(dataset_path, "Video")
    audio_dir = os.path.join(dataset_path, "Audio")
    videos = sorted(f[:-4] for f in os.listdir(video_dir) if f.endswith(".mp4"))
    audios = sorted(f[:-4] for f in os.listdir(audio_dir) if f.endswith(".wav"))
    log(f"Video files: {len(videos)} | Audio files: {len(audios)} (expected {NUM_ACTORS * CLIPS_PER_ACTOR} each)")

    # the common identifier of a clip is the filename without the modality code
    video_ids = {v[3:] for v in videos}
    audio_ids = {a[3:] for a in audios}
    log(f"Clips with video only: {len(video_ids - audio_ids)} | with audio only: {len(audio_ids - video_ids)}")

    per_actor = Counter(int(v.split("-")[6]) for v in videos)
    per_emotion = Counter(v.split("-")[2] for v in videos)
    wrong_actors = {a: c for a, c in per_actor.items() if c != CLIPS_PER_ACTOR}
    log(f"Actors found: {len(per_actor)} | actors with a number of clips != {CLIPS_PER_ACTOR}: {wrong_actors}")
    log(f"Clips per emotion code: {dict(sorted(per_emotion.items()))}")

    ok = len(videos) == len(audios) == NUM_ACTORS * CLIPS_PER_ACTOR and video_ids == audio_ids and not wrong_actors
    log("VERIFICATION " + ("PASSED" if ok else "FAILED"))
    return ok


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download and organize RAVDESS (speech, audio-video) for ADAPT.")
    parser.add_argument("--dataset_path", type=str, default=os.path.join("datasets", "datasets", "RAVDESS"))
    parser.add_argument("--keep_zips", action="store_true", help="keep the downloaded zip files after extraction")
    args = parser.parse_args()

    zip_dir = os.path.join(args.dataset_path, "zips")
    video_dir = os.path.join(args.dataset_path, "Video")
    audio_dir = os.path.join(args.dataset_path, "Audio")
    for d in (zip_dir, video_dir, audio_dir):
        os.makedirs(d, exist_ok=True)
    log(f"Dataset folder: {os.path.abspath(args.dataset_path)}")

    for file_info in get_file_list():
        zip_path = download(file_info, zip_dir)
        if file_info["key"].startswith("Video_Speech"):
            extract(zip_path, video_dir, prefix="01-01-", ext=".mp4")
        else:
            extract(zip_path, audio_dir, prefix="03-01-", ext=".wav")
        if not args.keep_zips:
            os.remove(zip_path)
            log(f"{file_info['key']}: zip removed")

    verify(args.dataset_path)

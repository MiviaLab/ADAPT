import os
import cv2
from .s3fd import S3FD
import torch, pickle
import warnings
from utils.preprocess import VideoPreProcesser
from utils.yaml_loader import YAMLLoader
from utils.misc import get_root_path
from tqdm import tqdm

class FaceDetector():
    
    def __init__(self, **settings):
        device = "cuda" if torch.cuda.is_available() else "cpu"

        self.model = S3FD(device=device, path_weight=settings["weights"])
        self.confidence_threshold = settings["confidence_threshold"]
        self.path = os.path.join(get_root_path(), settings["folder_path"], "face_pickle")
        os.makedirs(self.path, exist_ok=True)
    
    
    def detect(self, frames : list, keep_best : bool = False):
        '''
        Args:
            keep_best (bool): if True, when more than one face is detected in a frame the one with the highest
                confidence is kept (and reported) instead of raising an exception.
        '''
        frames = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames]
        # first list is the frame, second list all bb for that frame, third list is the bb for that face
        bb = [self.model.detect_faces(f, self.confidence_threshold) for f in frames] # [[[x1, y1, x2, y2, confidence]]]
        
        bboxes = list()
        for i, b in enumerate(bb):
            if len(b) > 1:
                if not keep_best:
                    raise Exception("More than one face detected for frame %d" % i)
                best = max(range(len(b)), key=lambda j: b[j][4])
                print(f"[face_detector] frame {i}: {len(b)} faces detected -> kept the most confident one "
                      f"{[round(float(x), 2) for x in b[best]]}, discarded {[[round(float(x), 2) for x in d] for j, d in enumerate(b) if j != best]}")
                b = [b[best]]
            bboxes.append(b[0])
        
        return bboxes # [[x1, y1, x2, y2, confidence], ...]

    
    def resize_frames(self, frames, target_size=(480, 360)):
        height, width, _ = frames[0].shape
        target_width, target_height = target_size
        target_aspect = target_width / target_height
        original_aspect = width / height
        
        if original_aspect > target_aspect: 
            new_width = int(height * target_aspect)
            new_height = height
        else: 
            new_width = width
            new_height = int(width / target_aspect)
        
        processed_frames = []
        for frame in frames:
            frame_resized = cv2.resize(frame, (width, height))
            x_start = (width - new_width) // 2
            y_start = (height - new_height) // 2
            frame_cropped = frame_resized[y_start:y_start + new_height, x_start:x_start + new_width]
            frame_final = cv2.resize(frame_cropped, (target_width, target_height))
            processed_frames.append(frame_final)
        
        return processed_frames
    

    def bboxes2pickle(self, bb, filename):
        path = os.path.join(self.path, filename + ".pkl")
        with open(path, 'wb') as f:
            pickle.dump(bb, f)
    
    
    def draw_bboxes_frames(self, frames, bounding_boxes, thickness=3):
        for i, frame in enumerate(frames):
            self._draw_bboxes_single_frame(frame, bounding_boxes[i], thickness)

    
    def _draw_bboxes_single_frame(self, image, bbox, thickness=3):
        output = image.copy()

        p1 = (int(bbox[0]), int(bbox[1])) # top left
        p2 = (int(bbox[2]), int(bbox[3])) # bottom right
        green = int(bbox[4] * 255)  # confidence
        output = cv2.rectangle(output, p1, p2, (255, green, 0), thickness)
        cv2.imshow("Face Detection", output)
        cv2.waitKey()



   


if __name__ == '__main__':
    import argparse
    import numpy as np

    CONFIG_NAME = "conf/gender/config_multimodal_freeze.yml"  # any sub configuration file works: the "faceDetector" section is identical across all of them

    parser = argparse.ArgumentParser(description="Pre-compute the S3FD face bounding boxes of every video of a dataset.")
    parser.add_argument("--config", type=str, default=CONFIG_NAME, help="sub configuration file with the 'faceDetector' section")
    parser.add_argument("--dataset_path", type=str, default=None, help="folder with the videos (overrides faceDetector.dataset_path)")
    parser.add_argument("--folder_path", type=str, default=None, help="dataset root, relative to the project root: the pickles go in <folder_path>/face_pickle (overrides faceDetector.folder_path)")
    parser.add_argument("--ext", type=str, default=".flv", help="video extension (.flv for CREMA-D, .mp4 for RAVDESS)")
    parser.add_argument("--overwrite", action="store_true", help="recompute the pickles that already exist")
    parser.add_argument("--num_shards", type=int, default=1, help="split the videos in N shards, to run N detectors in parallel (e.g. N SLURM jobs)")
    parser.add_argument("--shard_index", type=int, default=0, help="index (0..N-1) of the shard processed by this run")
    parser.add_argument("--keep_best", action="store_true", help="when more than one face is detected in a frame, keep the most confident one instead of discarding the video")
    args = parser.parse_args()

    warnings.filterwarnings("ignore", category=Warning)
    config_path = os.path.join(get_root_path(), args.config)

    loader = YAMLLoader(config_path=config_path, key="faceDetector")
    settings = loader.get_settings()
    if args.dataset_path:
        settings["dataset_path"] = args.dataset_path
    if args.folder_path:
        settings["folder_path"] = args.folder_path
    dataset_path = settings["dataset_path"]
    
    detector = FaceDetector(**settings)
    preprocesser = VideoPreProcesser(config_path=config_path)
    print(f"[face_detector] videos: {dataset_path} (*{args.ext}) -> pickles: {detector.path}")
    print(f"[face_detector] confidence threshold: {detector.confidence_threshold} | device: {detector.model.device}")

    files = sorted(f for f in os.listdir(dataset_path) if f.endswith(args.ext))
    print(f"[face_detector] {len(files)} videos found")
    if args.num_shards > 1:
        files = files[args.shard_index::args.num_shards]
        print(f"[face_detector] shard {args.shard_index}/{args.num_shards}: {len(files)} videos")
    errors = list()
    skipped, done = 0, 0
    num_frames, confidences = [], []
    file : str
    for file in tqdm(files, total=len(files)):
        video_path = os.path.join(dataset_path, file)
        filename = os.path.splitext(file)[0]

        if not args.overwrite and os.path.exists(os.path.join(detector.path, filename + ".pkl")):
            skipped += 1
            continue

        try:
            frames = preprocesser.video2frames(video_path, ext=args.ext)
            # frames = detector.resize_frames(frames) # uncomment this line if you want to resize the frames for demo
            bb = detector.detect(frames, keep_best=args.keep_best)
            assert len(bb) == len(frames)
            # detector.draw_bboxes_frames(frames, bb)
            detector.bboxes2pickle(bb, filename)
            done += 1
            num_frames.append(len(frames))
            confidences.append(float(np.mean([b[4] for b in bb])))
            if done == 1:
                h, w = frames[0].shape[:2]
                print(f"\n[face_detector] first video {file}: {len(frames)} frames {w}x{h}, first bbox {[round(float(x), 1) for x in bb[0]]}")
        except Exception as e:
            print("Exception:\n{}\nfile: {}".format(e, file))
            errors.append(file)

    print(f"[face_detector] processed: {done} | already present (skipped): {skipped} | errors: {len(errors)}")
    if num_frames:
        print(f"[face_detector] frames per video: min {min(num_frames)}, mean {np.mean(num_frames):.1f}, max {max(num_frames)} | "
              f"mean detection confidence: {np.mean(confidences):.3f}")
    print("Errors: ", errors)

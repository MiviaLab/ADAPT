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
    
    
    def detect(self, frames : list):
        frames = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames]
        # first list is the frame, second list all bb for that frame, third list is the bb for that face
        bb = [self.model.detect_faces(f, self.confidence_threshold) for f in frames] # [[[x1, y1, x2, y2, confidence]]]
        
        bboxes = list()
        for i, b in enumerate(bb):
            if len(b) > 1:
                raise Exception("More than one face detected for frame %d" % i)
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
    CONFIG_NAME = "conf/gender/config_multimodal_freeze.yml"  # any sub configuration file works: the "faceDetector" section is identical across all of them
    
    warnings.filterwarnings("ignore", category=Warning)
    config_path = os.path.join(get_root_path(), CONFIG_NAME)

    loader = YAMLLoader(config_path=config_path, key="faceDetector")
    settings = loader.get_settings()
    dataset_path = settings["dataset_path"]
    
    detector = FaceDetector(**settings)
    preprocesser = VideoPreProcesser(config_path=config_path)

    files = os.listdir(dataset_path)
    errors = list()
    file : str
    for file in tqdm(files, total=len(files)):
        if not file.endswith(".flv"):
            continue

        video_path = os.path.join(dataset_path, file)
        filename = file.split(".")[0]

        try:
            frames = preprocesser.video2frames(video_path, ext=".flv")
            # frames = detector.resize_frames(frames) # uncomment this line if you want to resize the frames for demo
            bb = detector.detect(frames)
            assert len(bb) == len(frames)
            # detector.draw_bboxes_frames(frames, bb)
            detector.bboxes2pickle(bb, filename)
        except Exception as e:
            print("Exception:\n{}\nfile: {}".format(e, file))
            errors.append(file)

    print("Errors: ", errors)

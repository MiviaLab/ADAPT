import time
import numpy as np
import albumentations as A
import pickle
import torchaudio
import torchaudio.transforms as transforms
import torch.nn.functional as F
import matplotlib.pyplot as plt
import torch
from utils.yaml_loader import YAMLLoader
import cv2


##############################################################################
# -------------------------- Audio Pre-Processing -------------------------- #
##############################################################################

class AudioPreProcesser():

    # The following dictionary defines the main window funtions
    # In practice, the window function is applied to each audio frame (i.e. group of audio samples)
    # It is useful for the spectrogram computation
    windows = {
        "hann": torch.hann_window,
        "hamming": torch.hamming_window,
        "blackman": torch.blackman_window,
        "bartlett": torch.bartlett_window
    }
    
    def __init__(self, config_path = "config.yml", model_name = None):

        # Audio encoder name       
        self.model_name = model_name

        ############################
        # Get the configuration info

        loader_json = YAMLLoader(config_path = config_path, key = "audio")
        self.waveform_settings : dict = loader_json.get_settings(["preprocess", "waveform"])
        self.mel_spectogram_settings : dict = loader_json.get_settings(["preprocess", "mel_spectogram"])

        try:
            self.mel_spectogram_settings["window_fn"] = self.windows[self.mel_spectogram_settings["window_fn"]]
        except KeyError:
            raise ValueError(f"Invalid window function: {self.mel_spectogram_settings['window_fn']}. Choose from {list(self.windows.keys())}")
        
        win_sec = self.mel_spectogram_settings["n_fft"] / self.waveform_settings["sample_rate"]
        self.mel_spectogram_settings["win_length"] = int(win_sec * self.waveform_settings["sample_rate"])
        self.mel_spectogram_settings["hop_length"] = self.mel_spectogram_settings["win_length"] // 2

        self.mfcc_settings : dict = loader_json.get_settings(["preprocess", "mfcc"])
        self.mfcc_settings['melkwargs'] = self.mel_spectogram_settings
        ############################

    def load_audio_from_model(self, waveform, show=False):
        if self.model_name in ["conformer"]:
            mel_spectrogram : torch.Tensor = self.waveform2spectrogram(waveform) # (channel, n_mels, time)

            # if show:
            #     self.audio_preprocesser.plot_melspectrogram(mel_spectrogram)
            
            return mel_spectrogram
        
        elif self.model_name in ["hubert", "wav2vec2", "nvidiaAudioEnc"]:
            # if show:
            #     self.audio_preprocesser.plot_waveform(waveform)
        
            return waveform # (channel, time)
        
        elif self.model_name in ["asd"]:
            mfcc = self.waveform2mfcc(waveform)
            return mfcc # (channel, n_mfcc, time)

        else:
            
            raise Exception(f"{self.model_name} model input not specified in audio preprocesser.")

        
    def resample_audio(self, waveform, sample_rate):
        return transforms.Resample(sample_rate, self.waveform_settings["sample_rate"])(waveform)


    def waveform2spectrogram(self, waveform):
        return transforms.MelSpectrogram(**self.mel_spectogram_settings, sample_rate=self.waveform_settings["sample_rate"])(waveform) # (channel, n_mels, time)
    
    def waveform2mfcc(self, waveform):
        return transforms.MFCC(sample_rate=self.waveform_settings['sample_rate'], **self.mfcc_settings)(waveform)

    def plot_melspectrogram(self, melspectrogram:torch.Tensor) -> None:
        mel_spectrogram_db = torchaudio.transforms.AmplitudeToDB()(melspectrogram)
        plt.figure(figsize=(10, 4))
        plt.imshow(mel_spectrogram_db[0].detach().numpy(), cmap='viridis', origin='lower', aspect='auto')
        plt.colorbar(format='%+2.0f dB')
        plt.title('Mel Spectrogram')
        plt.ylabel('Mel Frequency bins')
        plt.xlabel('Time frames')
        plt.tight_layout()
        plt.show()
    

    def plot_waveform(self, waveform):
        plt.figure(figsize=(15, 5))
        plt.plot(waveform.t().numpy())
        plt.title("Waveform")
        plt.xlabel("Time (samples)")
        plt.ylabel("Amplitude")
        plt.xlim(0, waveform.size(1))  
        plt.grid()
        plt.show()
    
    
    def fix_audio_length(self, waveform : torch.Tensor): # (channel, time)
        fixed_length = int(self.waveform_settings["fixed_time"] * self.waveform_settings["sample_rate"])

        if waveform.shape[1] > fixed_length:
            waveform = waveform[:, :fixed_length] # cut the waveform
        else:
            padding = (0, fixed_length - waveform.shape[1])
            waveform = F.pad(waveform, padding, mode=self.waveform_settings["pad_mode"], value=self.waveform_settings["pad_value"])
        
        return waveform

##############################################################################
# -------------------------- Video Pre-Processing -------------------------- #
##############################################################################

class VideoPreProcesser(): 
    
    def __init__(self,*, config_path = None, model_name = None):
        if config_path:
            loader_json = YAMLLoader(config_path = config_path)
            self.face_settings = loader_json.get_settings(["faceDetector"])
        
        if model_name is not None:
            name = model_name.split("_")[0] if "_" in model_name else model_name
            self.video_settings = loader_json.get_settings(["video", name, "preprocess"])
            self.model_name = model_name
        

    def video2frames(self, file_path, ext : str = None, frame_step = 1, show = False):
        '''
        It reads a video file and returns the corresponding list of frames.

        Args:
            file_path (str): path to the video file
            ext (str, optional): file extension (ex. ".mp4", ".flv", ...)
            frame_step (int, optional): it defines how many frames to skip between each frame read. Defaults to 1.
            show (bool, optional): it shows frames while reading. Defaults to False.

        Returns:
            list: list of frames
        '''

        if ext:
            if(ext not in file_path):
                raise Exception(f"file must be in {ext} format!")

        # Opening is retried: on the shared filesystem a video can occasionally fail to open (transient I/O error),
        # which would otherwise make the whole training crash (video2frames returning None)
        cap = cv2.VideoCapture(file_path)
        for attempt in range(5):
            if cap.isOpened():
                break
            print(f"Warning: unable to open video {file_path} (attempt {attempt + 1}/5), retrying", flush=True)
            time.sleep(2)
            cap = cv2.VideoCapture(file_path)
        if not cap.isOpened():
            raise IOError(f"Unable to open video {file_path}")

        frame_count = 0
        frame_list = []

        while True:
            ret, frame = cap.read()
            
            if not ret:
                break
            
            # if show:
            #     self.show_frames([frame])
            
            if frame_count % frame_step == 0:
                frame_list.append(frame)
            
            frame_count += 1
        
        cap.release()
        return frame_list


    def uniform_sampling(self, frames : list, num_frames : int = None):
        num_frames = num_frames if num_frames else self.video_settings["num_frames"]
        
        if num_frames <= 0:
            return frames, np.array(list(range(len(frames))))
        
        total_frames = len(frames)
        sample_size = min(num_frames, total_frames)
        frame_indices = np.linspace(0, total_frames - 1, sample_size, dtype=int) # uniform sampling
        return [frames[index] for index in frame_indices], frame_indices
    

    def get_preprocessing(self):
        preprocessing = None
        if self.model_name == "slowfast":
            preprocessing = A.Sequential([
                A.Normalize(mean=self.video_settings["mean"], std=self.video_settings["std"], max_pixel_value=255., p=1., always_apply=True),
                A.SmallestMaxSize(max_size=self.video_settings["side_scale"], always_apply=True, p=1.),
                A.CenterCrop(height=self.video_settings["center_crop"], width=self.video_settings["center_crop"], always_apply=True, p=1.),
            ], p=1.)

        elif self.model_name == "r2plus1d":
            preprocessing = A.Sequential([
                A.Resize(height=self.video_settings["h"], width=self.video_settings["w"], always_apply=True, p=1., interpolation=cv2.INTER_LINEAR), # bilinear
                A.CenterCrop(height=self.video_settings["center_crop"], width=self.video_settings["center_crop"], always_apply=True, p=1.),
                A.Normalize(mean=self.video_settings["mean"], std=self.video_settings["std"], max_pixel_value=255., p=1., always_apply=True),
            ], p=1.)
        
        elif self.model_name == "resnet3d":
            preprocessing = A.Sequential([
                A.Normalize(mean=self.video_settings["mean"], std=self.video_settings["std"], max_pixel_value=255., p=1., always_apply=True),
                A.SmallestMaxSize(max_size=self.video_settings["side_scale"], always_apply=True, p=1.),
                A.CenterCrop(height=self.video_settings["center_crop"], width=self.video_settings["center_crop"], always_apply=True, p=1.),
            ], p=1.)
        
        elif self.model_name == "swin3d":
            preprocessing = A.Sequential([
                A.Resize(height=self.video_settings["h"], width=self.video_settings["w"], always_apply=True, p=1., interpolation=cv2.INTER_LINEAR), # bilinear
                A.CenterCrop(height=self.video_settings["center_crop"], width=self.video_settings["center_crop"], always_apply=True, p=1.),
                A.Normalize(mean=self.video_settings["mean"], std=self.video_settings["std"], max_pixel_value=255., p=1., always_apply=True),
            ], p=1.)
        
        elif "convnext" in self.model_name:
            size = self.model_name.split("_")[-1]
            preprocessing = A.Sequential([
                A.Resize(height=self.video_settings["h_" + size], width=self.video_settings["w_" + size], always_apply=True, p=1., interpolation=cv2.INTER_LINEAR), # bilinear
                A.CenterCrop(height=self.video_settings["center_crop"], width=self.video_settings["center_crop"], always_apply=True, p=1.),
                A.Normalize(mean=self.video_settings["mean"], std=self.video_settings["std"], max_pixel_value=255., p=1., always_apply=True),
            ], p=1.)
        
        elif self.model_name == "nvidiaVideoEnc":
            preprocessing = A.Sequential([
                # 1. Resize the smallest image side to max_size, preserving the aspect ratio
                A.SmallestMaxSize(
                    max_size=self.video_settings["side_scale"], 
                    interpolation=cv2.INTER_CUBIC, # standard value for ViT models
                    p=1. # probability to apply the current transformation
                ),
                # 2. Crop the central area of the image
                A.CenterCrop(
                    height=self.video_settings["h"], 
                    width=self.video_settings["w"], 
                    p=1.
                ),
                # 3. Normalization
                A.Normalize(mean=self.video_settings["mean"], 
                            std=self.video_settings["std"], 
                            max_pixel_value=255., # useful to obtain normalized images with pixels in [0,1]      
                            p=1.
                            ),
            ], p=1.)

        if preprocessing is None:
            raise Exception(f"Invalid model name: {self.model_name}.")
        
        return preprocessing
    
    
    def crop_face(self, frames, bboxes : list, frame_indicies : np = None, padding : int = None, show=False, max_width = 300, max_height = 250): # 1.2 means 20% padding
        padding = padding if padding else self.face_settings["padding_bb"]
        
        if frame_indicies is not None:
            bboxes = [bboxes[i] for i in frame_indicies]
        
        if len(bboxes) != len(frames):
            raise Exception("Frames and bboxes must have the same length.")
        
        # find the maximum width and height of the bboxes in order to crop all frames to the same size
        # max_width = max(int((x2 - x1) * padding) for x1, _, x2, _, _ in bboxes)
        # max_height = max(int((y2 - y1) * padding) for _, y1, _, y2, _ in bboxes)
            
        cropped_frames = list()
        for f, b in zip(frames, bboxes):
            x1, y1, x2, y2, _ = map(int, b)
            
            width = x2 - x1
            height = y2 - y1
            
            # half padding on each side of the bbox
            x1_padded = max(0, x1 - int((padding - 1) * width / 2)) 
            y1_padded = max(0, y1 - int((padding - 1) * height / 2))
            x2_padded = min(f.shape[1], x2 + int((padding - 1) * width / 2))
            y2_padded = min(f.shape[0], y2 + int((padding - 1) * height / 2))
            
            cropped = f[y1_padded:y2_padded, x1_padded:x2_padded]
            cropped = cv2.resize(cropped, (max_width, max_height), interpolation=cv2.INTER_LINEAR)  # resize to the maximum bbox size
            cropped_frames.append(cropped)
        
        # if show:
        #     self.show_frames(cropped_frames)
        
        return cropped_frames


    def show_frames(self, frames):
        for f in frames:
            cv2.imshow("Frame", f)
            cv2.waitKey()


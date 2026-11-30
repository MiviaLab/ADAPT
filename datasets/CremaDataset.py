import os
import torch
import cv2
import torchaudio
import torchvision.transforms as vision_transforms
import os, random
from utils.preprocess import AudioPreProcesser, VideoPreProcesser
import albumentations as A
from utils.misc import get_root_path
import pickle
import pandas as pd
import torchvision.transforms.v2 as v2 
from collections import Counter

'''
The following files have been removed from "VideoFlash", "AudioWAV" folders and "summaryTable.csv" file:

1076_MTI_NEU_XX.flv - very short, no audio
1076_MTI_SAD_XX.flv - error picture, no audio, very short
1064_TIE_SAD_XX.flv - file has no duration
1064_IEO_DIS_MD.flv - this file is actually 1 minute long and has all emotional displays for It's Eleven O'clock.
1047_IEO_SAD_LO.flv - very long, no audio
1047_IEO_FEA_LO.flv - black frames to be removed

1076_MTI_NEU_XX.wav - very short, no audio (WAV file is fine)
1076_MTI_SAD_XX.wav - no audio, very short
1064_TIE_SAD_XX.wav - file has no duration
1064_IEO_DIS_MD.wav - this file is actually 1 minute long and has all emotional displays for It's Eleven O'clock.
1047_IEO_SAD_LO.wav - no audio, very long
'''

PATH = os.path.join(get_root_path(), "datasets", "datasets")
PATH_CREMAD = os.path.join(PATH, "CREMA-D")
PATH_MIT = os.path.join(PATH, "MIT_indoor", "indoorCVPR_09", "Images")


class CremaDataset(torch.utils.data.Dataset):

    # Dataset layout (overridden by the subclasses managing other datasets, e.g. RavdessDataset)
    VIDEO_FOLDER = "VideoFlash"
    AUDIO_FOLDER = "AudioWAV"
    VIDEO_EXT = ".flv"
    AUDIO_EXT = ".wav"

    emotion_labels = { #emotion:int_label
        "ANG":0,
        "DIS":1,
        "FEA":2,
        "HAP":3,
        "NEU":4,
        "SAD":5,
    }    

    gender_labels = { #gender:int_label
        "Male":0,
        "Female":1
    }

    MIT_classes = [
    "airport_inside",
    "auditorium",
    "bookstore",
    "children_room",
    "classroom",
    "clothingstore",
    "computerroom",
    "concert_hall",
    "corridor",
    "dining_room",
    "garage",
    "grocerystore",
    "kitchen",
    "library",
    "livingroom",
    "lobby",
    "mall",
    "meeting_room",
    "movietheater",
    "office",
    "restaurant",
    "subway",
    "trainstation"
    ]

    def __init__(self, models : tuple, root : str = PATH_CREMAD, role : str = None, background_path:str = PATH_MIT, 
                green_screen : bool = True, frames_augment: v2.RandomApply = None, face_folder : str = None,
                config_path : str = "config.yml", kfold : int = None): 
        """
        Initializes the object for the CREMA-D dataset management.

        Args:
            models (tuple): A tuple (video_model_name, audio_model_name) specifying the 
                names of the encoders to be used (e.g., ("nvidiaVideoEnc", "nvidiaAudioEnc")).
                If one of the values is None, the respective modality will not be loaded.
            root (str): Root path of the CREMA-D dataset.s
            role (str): Specifies the subset to load (e.g., "train", "val", "test"). 
                It determines which CSV file to read for filenames and labels.
            background_path (str): Path to the directory containing background images (e.g., MIT Indoor) 
                to be used for green screen replacement.
            green_screen (bool): If True, enables the procedure to remove the original green 
                screen background and replace it with a random background image.
            frames_augment (v2.RandomApply): data augmentation 
                transformations to apply to the processed video frame sequence.
            face_folder (str): Path to the directory containing .pkl files with 
                face bounding boxes. If provided, frames will be cropped around the face.
            config_path (str): Path to the YAML configuration file containing preprocessing 
                parameters (resolution, mean, std, sample rate, etc.).
            kfold (int, optional): Index of the fold to load (e.g., 0, 1, 2, ...). If specified, 
                the dataset will look for CSV files in the 'kfold/kfold_{kfold}' subfolder.
        """

        self.root = root
        self.role = role
     
        if kfold is not None:
            label_dir = os.path.join(root, 'kfold', f"kfold_{kfold}")
        else:
            label_dir = root

        if not role:
            df = self._read_all_annotations()
            
        else: 
    
            df = pd.read_csv(os.path.join(label_dir, f"{role}.csv"))

            df["Sex"] = df["Sex"].replace(self.gender_labels)
            df["Emotion"] = df["Emotion"].replace(self.emotion_labels)
    
            self.demografics_dict = {row["ActorID"]: {"gender": row["Sex"], "age": 0} for _, row in df.iterrows()}  ########## age is not present in the file
            self.emotion_dict = {row["Filename"]: row["Emotion"] for _, row in df.iterrows()}
            self.filename_list = df["Filename"].tolist()

        # ------------- Filtering -------------
        # Ignore the name of the files not having a counterpart in the audio and video directories.
        # This disalignment has been noticed in the case of test.csv, train.csv and val.csv 
        # (i.e. when the 'role' attribute is specified).
        # However, this problem has been handled in this part of the code in order to be more general.
        filtered_list = []
        for filename in self.filename_list:
            video_exists : bool = os.path.exists(self._video_path(filename))
            audio_exists : bool = os.path.exists(self._audio_path(filename))

            if video_exists and audio_exists:
                filtered_list.append(filename)

        self.filename_list = filtered_list

        print(f"[{self.role if self.role else 'All'}] Original: {len(df)}, Filtered: {len(self.filename_list)}")
        # -------------------------------------

        self.audio_preprocesser = None
        self.video_preprocesser = None
        video, audio = models

        if video:
            self.background_path = background_path if green_screen else None
            self.green_screen : bool = green_screen
            self.video_preprocesser = VideoPreProcesser(config_path=config_path, model_name=video)
            
            preprocessing = self.video_preprocesser.get_preprocessing()
            self.video_preprocessing = A.Compose([preprocessing], p=1.,)
            self.frames_augment = frames_augment

            if face_folder:
                # Pre-load face bounding boxes from pickle files to enable fast spatial 
                # cropping and avoid real-time face detection during training
                self.face_dict = {}
                missing = [f for f in self.filename_list if not os.path.exists(os.path.join(face_folder, f + ".pkl"))]
                if missing:
                    raise FileNotFoundError(f"[{self.role}] {len(missing)} face bounding box files missing in {face_folder} (e.g. {missing[:5]}). "
                                            "Run the face detector first.")
                for filename in self.filename_list:
                    path = os.path.join(face_folder, filename + ".pkl")
                    with open(path, 'rb') as f:
                        bboxes = pickle.load(f)
                        self.face_dict[filename] = bboxes
            else:
                self.face_dict = None
        
        if audio:
            self.audio_preprocesser = AudioPreProcesser(config_path=config_path, model_name=audio)

        self._print_summary()


    def _print_summary(self):
        '''Debug print: number of actors/clips and label distribution of the loaded subset.'''
        role = self.role if self.role else 'All'
        actors = sorted({self._get_actor_from_filename(f) for f in self.filename_list})
        id2emo = {v: k for k, v in self.emotion_labels.items()}
        id2gen = {v: k for k, v in self.gender_labels.items()}
        emo_count = Counter(id2emo.get(self.emotion_dict[f], self.emotion_dict[f]) for f in self.filename_list)
        gen_actor = Counter(id2gen.get(self.demografics_dict[a]["gender"], self.demografics_dict[a]["gender"]) for a in actors)
        print(f"[{type(self).__name__}][{role}] root: {self.root}")
        print(f"[{type(self).__name__}][{role}] clips: {len(self.filename_list)} | actors: {len(actors)} {dict(gen_actor)} -> {actors}")
        print(f"[{type(self).__name__}][{role}] clips per emotion: {dict(sorted(emo_count.items()))}")
        print(f"[{type(self).__name__}][{role}] modalities: video={self.video_preprocesser is not None}, audio={self.audio_preprocesser is not None}, "
              f"face crop={getattr(self, 'face_dict', None) is not None}")
        
    
    def _read_all_annotations(self):
        '''
        Reads the labels of the whole dataset (used when no role is specified).
        It fills self.demografics_dict, self.emotion_dict and self.filename_list and returns the annotations dataframe.
        '''
        demographics_path = os.path.join(self.root, "VideoDemographics.csv")
        emotion_path = os.path.join(self.root, "summaryTable.csv")

        df = pd.read_csv(demographics_path)
        df["Sex"] = df["Sex"].replace(self.gender_labels)
        self.demografics_dict = {row["ActorID"]: {"gender": row["Sex"], "age": row["Age"]} for _, row in df.iterrows()}

        df = pd.read_csv(emotion_path)
        df["Emotion"] = df["FileName"].str.split("_").str[2]
        df["Emotion"] = df["Emotion"].replace(self.emotion_labels)
        self.emotion_dict = {row["FileName"]: row["Emotion"] for _, row in df.iterrows()}
        self.filename_list = df["FileName"].tolist()
        return df


    def _video_path(self, filename):
        return os.path.join(self.root, self.VIDEO_FOLDER, filename + self.VIDEO_EXT)


    def _audio_path(self, filename):
        return os.path.join(self.root, self.AUDIO_FOLDER, filename + self.AUDIO_EXT)


    def _get_actor_from_filename(self, filename):
        return int(filename.split("_")[0])


    def __getitem__(self, index):
        filename = self.filename_list[index]
        actorID = self._get_actor_from_filename(filename)
        
        emotion = self.emotion_dict[filename]
        age = self.demografics_dict[actorID]["age"]
        gender = self.demografics_dict[actorID]["gender"]

        empty = torch.zeros(1)

        x_video : torch.Tensor = self._load_video(filename) if self.video_preprocesser else empty # (time, channels, h, w)
        x_audio : torch.Tensor = self._load_audio(filename) if self.audio_preprocesser else empty # (channel, n_mels, time) 
        labels = (emotion, age, gender)

        # print(index)
        # print(f"filename: {filename}, actorID: {actorID}, emotion: {emotion}, gender: {gender}, age: {age}")
        
        return x_video, x_audio, labels

    def __len__(self):
        return len(self.filename_list)
    

    def _video_preprocessing(self, frames : list, frames2RGB : bool, show=False):
        if frames2RGB:
            frames = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames]

        if self.video_preprocessing is not None:
            # initialization
            additional_targets = dict() # addional targets are all the frames except the first one. It's for consistency with the video augmentations
            
            for i in range(len(frames) - 1):
                additional_targets[f"image{i}"] = "image"
            
            transform = A.Compose([self.video_preprocessing], additional_targets=additional_targets, p=1) # p=1 means that the transform is always applied (probability=1)

            # apply the transform
            input = {"image": frames[0]}
            
            for i, f in enumerate(frames[1:]):
                input[f"image{i}"] = f
            
            frames = transform(**input)
            
            # if show:
            #     for i in range(len(frames) - 1):
            #         cv2.imshow(f"transformed frame", frames[f"image{i}"])
            #         if cv2.waitKey() & 0xFF == ord('q'):
            #             break
        
        # --- Strictly necessary changes for torchvision v2 compatibility ---
        if isinstance(frames, list):
            # Convert list of frames to a video tensor (T, C, H, W) using v2 functional
            video_tensor = torch.stack([v2.functional.to_image(img) for img in frames])
        else:
            # Reconstruct the ordered list of frames from Albumentations dict to ensure temporal consistency
            ordered_frames = [frames["image"]]
            for i in range(len(frames) - 1):
                ordered_frames.append(frames[f"image{i}"])
            
            # Stack into a (T, C, H, W) tensor using v2
            video_tensor = torch.stack([v2.functional.to_image(f) for f in ordered_frames])
            
        # Convert to float32 and scale to [0, 1] to prevent TypeError in v2.RandAugment (affine, shear, etc.)
        return v2.functional.to_dtype(video_tensor, torch.float32, scale=True)   

    def _load_video(self, filename):
        frames, indicies = self._read_sampled_frames(filename)

        rgb = True
        if self.green_screen:
            frames = self._replace_green_screen_frames(frames)
            rgb = False
        
        if self.face_dict:
            frames = self.video_preprocesser.crop_face(frames, self.face_dict[filename], indicies)
        
        x_video : torch.Tensor = self._video_preprocessing(frames, rgb)

        if self.frames_augment:
            x_video = self.frames_augment(x_video)  # (time, channels, h, w)
            
        return x_video


    def _read_sampled_frames(self, filename):
        '''Reads the video and returns the uniformly sampled frames along with their indices.'''
        frames : list = self.video_preprocesser.video2frames(file_path=self._video_path(filename), ext=self.VIDEO_EXT)
        return self.video_preprocesser.uniform_sampling(frames)


    def _replace_green_screen_frames(self, frames : list, show=False):
        """it removes the foreground from the green screen frame and replaces it with the background.
        
        https://stackoverflow.com/questions/51719472/remove-green-background-screen-from-image-using-opencv-python

        Args:
            frame (_type_): current frame with green screen
            background (numpy.ndarray): background frame
            show (bool, optional): show the frame. Defaults to False.

        Returns:
            numpy.ndarray: frame with the green screen replaced by the background
        """
        index = random.randint(0, len(self.MIT_classes) - 1)
        # background_path = os.path.join(self.background_path, self.MIT_classes[index], self.role)
        background_path = os.path.join(self.background_path, self.MIT_classes[index])
        background_files_list = [b for b in os.listdir(background_path) if "gif" not in b] # remove gif files
        index = random.randint(0, len(background_files_list) - 1)
        background_path : str = os.path.join(background_path, background_files_list[index])
        background = cv2.imread(background_path)

        frames_with_background = []
        for f in frames:
            h, w, _ = f.shape

            try:
                background = cv2.resize(background, (w, h))
            except Exception:
                raise Exception(f"Background image {background_path} cannot be resized with the frame shape {f.shape}")

            # it converts the image to the LAB color space
            lab = cv2.cvtColor(f, cv2.COLOR_BGR2LAB)
            a_channel = lab[:, :, 1] # a channel is the green-magenta channel
            
            # Apply Otsu's thresholding on the a channel
            th = cv2.threshold(a_channel, 127, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
            
            # it takes the foreground from the green screen frame
            foreground = cv2.bitwise_and(f, f, mask=th) 

            # it removes the foreground from the background frame
            mask_inv = cv2.bitwise_not(th)  # Inverti la maschera per lo sfondo
            background_part = cv2.bitwise_and(background, background, mask=mask_inv)

            # add the two parts
            result = cv2.add(foreground, background_part)
            result = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)

            # see the result
            # opencv uses BGR color space but converts it to RGB for displaying. So, we need to convert the frame to RGB before giving it to model
            # if show:
            #     cv2.imshow("result", result)
            #     if cv2.waitKey(1) & 0xFF == ord('q'):
            #         break  
                
                # import matplotlib.pyplot as plt
                # # plt.imshow(result)
                # plt.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
                # plt.show()

            frames_with_background.append(result)
        
        return frames_with_background
    

    def _load_audio(self, filename):
        waveform, sr = torchaudio.load(self._audio_path(filename), normalize=True)   # waveform (channel, time)
        waveform = self.audio_preprocesser.resample_audio(waveform, sr)
        waveform = self.audio_preprocesser.fix_audio_length(waveform) 
        return self.audio_preprocesser.load_audio_from_model(waveform)
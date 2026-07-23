import torch
import onnx
import pathlib, logging, cv2, pickle
import albumentations as A
import torchaudio
import os
import re
import onnxruntime as ort
from utils.misc import *
from onnx import helper, TensorProto
from colorama import Fore
from utils.preprocess import AudioPreProcesser, VideoPreProcesser
from typing import Tuple
from torchvision.transforms import v2
from utils.yaml_loader import YAMLLoader

class MultimodalModel():
    '''
    This python class defines the behavior of the model employed for the demonstration.
    '''

    emotion = {
        0 : "Angry",
        1 : "Disgust",
        2 : "Fearful",
        3 : "Happy",
        4 : "Neutral",
        5 : "Sad"
    }

    gender = { 
        0 : "Male",
        1 : "Female"
    }
    

    def __init__(self, config_file : str = "demo_config.yml", device : str = "cuda"):
        '''
        Args:
            config_file (str): name of the file employed for the model configuration.
            device (str): the device where to load the model of interest.
        '''
        # -------- GET CONFIGURATION INFO -------- 
        loader = YAMLLoader(config_path=os.path.join(get_root_path(), "conf", config_file))
        settings = loader.get_settings()
        self.data_folder = settings.pop("data_folder")
        self.sub_config_path = settings.pop("config_path")
        self.checkpoint_folder = settings.pop("checkpoint_folder")
        self.task = settings.pop("task")
        self.optimize = settings.pop("optimize")

        settings = loader.convert_to_obj(params=settings)
        self.model_class = settings["model_class"]
        # -----------------------------------------

        self.device = device
        self.model = self._get_model()
        self.video_enc_name, self.audio_enc_name = self.model.encoders_name
        
        # -------- LOGGING --------
        logging.info(f"Model: {self.model.name.split('/')[-1]}")

        if self.task:
            logging.info(f"Task: {self.task.upper()}")
        else:
            logging.info(f"Task: MULTITASK")
        
        logging.info(f"Config: {config_file}")
        # --------------------------
        
        self.model.eval() 

        self.video_preprocesser = VideoPreProcesser(config_path=self.sub_config_path, model_name=self.video_enc_name)
        self.audio_preprocesser = AudioPreProcesser(config_path=self.sub_config_path, model_name=self.audio_enc_name)

        self.ort_session = None
        if self.optimize:
            self._setup_tensorrt()
    
    
    def __call__(self, x_video : torch.Tensor, x_audio : torch.Tensor) -> dict:

        if self.optimize and self.ort_session:
            # Get the inputs' names defined into the .onnx file
            input_names = [inp.name for inp in self.ort_session.get_inputs()]

            if not input_names:
                raise RuntimeError("The loaded ONNX file has no inputs!")

            # Log-Mel spectrogram computation out of the ONNX graph
            # It leads to a correct graph
            audio_enc = self.model.audio_encoder

            if x_audio.ndim == 3:
                x_audio_1d = x_audio.squeeze(1)
            else:
                x_audio_1d = x_audio

            x_list = [sample.cpu().numpy() for sample in x_audio_1d]
            
            x_mel = audio_enc.processor(
                x_list,
                sampling_rate=audio_enc.sample_rate,
                return_tensors="pt",
                padding="max_length",
                truncation=True
            ).input_features  # (B, 128, 3000)

            # By default, ONNX Runtime always places input(s) and output(s) on CPU:
            # see https://onnxruntime.ai/docs/api/python/api_summary.html
            # Thus, it is necessary to move input data to the cpu, if not already there
            onnx_inputs = {
                input_names[0]: x_video.cpu().numpy(), 
                input_names[1]: x_mel.cpu().numpy()
            }

            # NOTE: 
            # self.ort_session.run() returns a list of results, one for each output name specified in
            # torch.onnx.export().
            # However, the output has to be a dictionary having output_names values as keys and the corresponding
            # results (converted in torch.Tensor) as values.
            # The following lines are useful to manage this situation.

            # Get the output names (i.e. the ones defined for the ONNX model)
            output_names = [out.name for out in self.ort_session.get_outputs()]

            # Inference
            outputs_list = self.ort_session.run(output_names, onnx_inputs)

            # Build the dictionary: zip is useful to map each output list to the corresponding name
            logits : dict = dict(zip(output_names, outputs_list))
            logits = {k: torch.from_numpy(v).to(self.device) for k, v in logits.items()}
        else:
            x_video = x_video.to(self.device)
            x_audio = x_audio.to(self.device)

            with torch.no_grad():
                logits : dict = self.model(x_video, x_audio) # raw results
        
        pred = self.model._get_pred(logits)
        
        if isinstance(pred, dict):
            # Multitask scenario
            emotion = self.emotion[pred['emotion'].item()]
            gender = self.gender[pred['gender'].item()]
            data = {'emotion': emotion, 'gender': gender}
        else:
            # Single-task scenario
            data = {self.task.lower(): getattr(self, self.task.lower())[pred.item()]}

        return data
    

    def preprocessing(self, filename: str) -> Tuple[torch.Tensor, torch.Tensor, list, list]:
        '''
        This method reads the video and audio data from the MultimodalMultitask/demo/data folder, 
        then pre-processes them.

        Args:
            filename (str): name of the associated video and audio files.

        Returns:
            Tuple[torch.Tensor, torch.Tensor, list, list]: the tuple containing the pre-processed video and audio files,
            together with the lists of frames and bounding-boxes.
        '''
        video_path = os.path.join(self.data_folder, "Video", f"{filename}.mp4")
        audio_path = os.path.join(self.data_folder, "Audio", f"{filename}.wav")

        for path in [video_path, audio_path]:
            if not os.path.exists(path):
                raise FileNotFoundError(f"{path} file not found!")

        x_video, frames, bboxes = self._load_video(video_path)
        x_audio = self._load_audio(audio_path)

        return x_video, x_audio, frames, bboxes
    

    def _load_video(self, video_path : str):
        '''
        This method pre-processes a given video file.

        Args:
            video_path (str): path to the video file.

        Returns:
            Tuple: tuple containing the pre-processed video file, the corresponding frames and bounding-boxes. 
        '''
        frames : list = self.video_preprocesser.video2frames(video_path)
        frames, indicies = self.video_preprocesser.uniform_sampling(frames)
        frames_to_draw = frames.copy()
        bboxes = self._read_bboxes(video_path)

        if bboxes:
            frames = self.video_preprocesser.crop_face(frames, bboxes, indicies)

        frames = [cv2.cvtColor(f.copy(), cv2.COLOR_BGR2RGB) for f in frames]
        preprocess = A.Compose([self.video_preprocesser.get_preprocessing()], p=1.,) # get the transformation pipeline

        additional_targets = dict() 

        for i in range(len(frames) - 1):
            additional_targets[f"image{i}"] = "image"
        
        transform = A.Compose([preprocess], additional_targets=additional_targets, p=1)

        input = {"image": frames[0]}
        
        for i, f in enumerate(frames[1:]):
            input[f"image{i}"] = f
        
        frames = transform(**input) # apply the transformation pipeline to each video frame    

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
        x_video : torch.Tensor = v2.functional.to_dtype(video_tensor, torch.float32, scale=True)

        # x_video has shape (T, C, H, W) 
        if x_video.ndim == 4:
            x_video = x_video.unsqueeze(0) # add B dim --> (B, T, C, H, W)
    
        return x_video, frames_to_draw, bboxes
       

    def _load_audio(self, audio_path :str):
        '''
        This method pre-processes a given audio file.

        Args:
            audio_path (str): path to the audio file.

        Returns:
            Tensor: tensor representing the pre-processed audio file. 
        '''
        waveform, sr = torchaudio.load(audio_path, normalize=True)
        waveform = self.audio_preprocesser.resample_audio(waveform, sr)
        waveform = self.audio_preprocesser.fix_audio_length(waveform) 

        x_audio = self.audio_preprocesser.load_audio_from_model(waveform)

        # x_audio has shape (C, T)
        if x_audio.ndim == 2:
            x_audio = x_audio.unsqueeze(0) # add B dim --> (B, C, T)

        return x_audio
    

    def _read_bboxes(self, video_path: str):
        '''
        This function loads the (face) bounding-boxes associated with the given video file.

        Args:
            video_path (str): path to the given video file.

        Returns:
            The bounding-boxes associated with the given video file, if the corresponding .pkl file exists, None otherwise.
        '''
        video_path = pathlib.Path(video_path) 
        path = os.path.join(self.data_folder, "BBoxes", f"{video_path.stem}.pkl") 

        if os.path.exists(path):
            with open(path, 'rb') as file:
                bboxes = pickle.load(file)
            return bboxes
        else:
            return None


    def _get_model(self):
        '''
        This method loads the model of interest from the best checkpoint 
        (i.e. the one corresponding to the lowest validation loss value).

        Returns:
            lightning.LightningModule: the model instance.
        '''
        # NOTE we consider only the positive values for the validation loss metric
        # NOTE the checkpoint files are named in the following way: "epoch=XX-val_loss=X.XX.ckpt" 
        #       (in the single task scenario) or "epoch=XX-val_MT_loss=X.XX.ckpt" (in the multi task scenario)
        if not self.checkpoint_folder:
            raise ValueError("Checkpoint folder not specified in the config file!")

        ckpt_list = find_files(self.checkpoint_folder, '.ckpt')
        matching_ckpts = [model for model in ckpt_list if ("loss=" in model and "loss=-" not in model)]
        pattern = re.compile(r"loss=([0-9]*\.?[0-9]+)")

        if not matching_ckpts:
            raise FileNotFoundError("No checkpoint available!")
        best_ckpt = min(matching_ckpts, key=lambda path: float(pattern.search(path).group(1)))
        
        model = self.model_class.load_from_checkpoint(best_ckpt) # load_from_checkpoint() is lightning.LightningModule method
        model.to(self.device)
        
        return model


    def _export_model_to_onnx(self, onnx_path : str):
        '''
        This method exports the current model to the onnx format.
        It is a fundamental step because TensorRT reads the model info from a .onnx file.

        Args:
            onnx_path (str): path where the .onnx file will be stored.           
        '''

        # ----- CREATE A DUMMY INPUT -----
        # TensorRT is a static system. Thus, It needs to know from the start 
        # the shape of the input the model will receive.

        # DUMMY VIDEO
        loader = YAMLLoader(config_path = self.sub_config_path, key = "video")
        settings : dict = loader.get_settings([self.video_enc_name, "preprocess"])
        B = 1                       # batch_size (#video files)
        T = settings["num_frames"]  # frame number
        C = 3                       # channel size (RGB)
        H = settings["h"]           # frame height
        W = settings["w"]           # frame width
        # NOTE: ViT wants input images with pixels in [0,1] --> we generate random values with torch.rand (not torch.randn)
        x_video = torch.rand(B, T, C, H, W)

        # DUMMY AUDIO 
        x_mel = torch.randn(1, 128, 3000)
        # --------------------------------

        # The following lines are used to manage both single task and multitask scenarios
        output_names = []
        if not self.task:
            output_names = ['emotion', 'gender']
        else:
            match self.task.lower():
                case "emotion":
                    output_names = ['emotion']
                case "gender":
                    output_names = ['gender']

        # Explicit forward without ViT and Whisper's processors
        # It is necessary for a correct ONNX translation
        def export_forward(x_video, x_mel):

            # -------- VIDEO ENCODER -------- #
            video_enc = self.model.video_encoder
            B, T, C, H, W = x_video.shape
            x_video = x_video.view(B * T, C, H, W)
            
            prm = next(video_enc.model.parameters())
            x_video = x_video.to(device=prm.device, dtype=prm.dtype)
            
            if video_enc.fine_tuning == "vpt":
                outputs = video_enc.model(x_video)
            else:
                outputs = video_enc.model(pixel_values=x_video)
            
            out_video = outputs.pooler_output  # (B*T, 1024)
            out_video = out_video.view(B, T, -1)

            if video_enc.temporal_pooling:
                out_video = torch.mean(out_video, dim=1)

            out_video = out_video.to(dtype=video_enc.norm.weight.dtype)

            out_video = torch.nn.functional.gelu(video_enc.norm(out_video))

            # -------- AUDIO ENCODER -------- #
            audio_enc = self.model.audio_encoder

            if audio_enc.fine_tuning == "vpt":
                out_audio = audio_enc.model(x_mel).last_hidden_state
            else:
                prm = next(audio_enc.model.parameters())
                x_mel = x_mel.to(device=prm.device, dtype=prm.dtype)
                out_audio = audio_enc.model(input_features=x_mel).last_hidden_state

            if audio_enc.temporal_pooling:
                out_audio = torch.mean(out_audio, dim=1)

            out_audio = out_audio.to(dtype=audio_enc.norm.weight.dtype)
            out_audio = torch.nn.functional.gelu(audio_enc.norm(out_audio))

            x_concat = torch.cat((out_video, out_audio), dim=-1)

            return self.model.soft_sharing(x_concat)

        original_forward = self.model.forward
        self.model.forward = export_forward

        #dynamic_axes = {
        #'video': {0: 'batch_size'},
        #'audio': {0: 'batch_size'}
        #}
        #for name in output_names:
        #    dynamic_axes[name] = {0: 'batch_size'}
        # --------------------------------
        
        torch.onnx.export(
            self.model,
            (x_video.to(self.device), x_mel.to(self.device)), # input data (It should be a tuple of tensors)
            onnx_path,
            export_params = True,
            opset_version = 17,
            input_names = ['video', 'audio_mel'],
            output_names = output_names, # these are the keys used in the logits dictionary
            # The following argument is useful to treat the batch size as a dynamic parameter
            # despite the static nature of TensorRT
            #dynamic_axes = dynamic_axes
        )

        self.model.forward = original_forward

        model_onnx = onnx.load(onnx_path, load_external_data=False)

        # Build  the input for the ONNX graph manually
        video_input = helper.make_tensor_value_info('video', TensorProto.FLOAT, list(x_video.shape))
        audio_input = helper.make_tensor_value_info('audio_mel', TensorProto.FLOAT, list(x_mel.shape))
        del model_onnx.graph.input[:]
        model_onnx.graph.input.extend([video_input, audio_input])

        onnx.save(
            model_onnx,
            onnx_path,
            save_as_external_data=True,
            all_tensors_to_one_file=True,
            location=os.path.basename(onnx_path) + ".data"
        )
        
        onnx.checker.check_model(onnx_path)
        logging.info(f"{Fore.GREEN}\tONNX model validation passed!{Fore.RESET}")


    def _setup_tensorrt(self):
        '''
        This method manages the exportation to ONNX and the creation of the TensorRT Engine.
        '''
        optimization_folder = os.path.join(get_root_path(), "demo", "optimization")
        os.makedirs(optimization_folder, exist_ok=True)
        onnx_path = os.path.join(optimization_folder, "multimodal_model.onnx")
        engine_cache_folder = os.path.join(optimization_folder, "trt_engine_cache")
        os.makedirs(engine_cache_folder, exist_ok=True)

        # Exportation to ONNX
        if not os.path.exists(onnx_path):
            logging.info(f"{Fore.YELLOW}\tONNX exportation in progress...{Fore.RESET}")
            self._export_model_to_onnx(onnx_path)

        model_onnx = onnx.load(onnx_path, load_external_data=False) # load just the graph, not the weights

        if not model_onnx.graph.input:
            os.remove(onnx_path)
            raise RuntimeError("ONNX file has no inputs — file deleted, please re-run to regenerate.")

        # ONNX Runtime configuration with TensorRT Provider
        providers = [
            ('TensorrtExecutionProvider', {
                'device_id': 0,
                'trt_fp16_enable': False,
                'trt_engine_cache_enable': True,
                'trt_engine_cache_path': engine_cache_folder,
                'trt_max_workspace_size': 2147483648, # 2GB
            }),
            'CUDAExecutionProvider',
            'CPUExecutionProvider'
        ]
        
        logging.info("TensorRT Engine initialization in progress...")

        self.ort_session = ort.InferenceSession(onnx_path, providers=providers)
        if not self.ort_session.get_inputs():
            os.remove(onnx_path)
            raise RuntimeError("ONNX session has no inputs — corrupted file deleted, please re-run.")

        logging.info("TensorRT is ready!")
        

    def __str__(self):
        return self.model.name

if __name__ == '__main__':
    print(ort.get_available_providers())

    # EXPECTED OUTPUT:
    # ['TensorrtExecutionProvider', 'CUDAExecutionProvider', 'CPUExecutionProvider']
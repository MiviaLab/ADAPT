import torch.nn as nn
import torch
from torchaudio.models import Conformer
from utils.yaml_loader import YAMLLoader
from transformers.modeling_outputs import BaseModelOutput
from transformers import Wav2Vec2Model, AutoProcessor, HubertModel, AutoModelForCTC, AutoModel
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model

__slots__ = ["ConformerEncoder", "HubertEncoder", "Wav2Vec2Encoder", "ASDEncoder", "NvidiaAVLMAudioEncoder"]

class AudioEncoder():

    def __init__(self, name : str = None, config_path : str = None):
        self.name = name if name else None
        self.loader = YAMLLoader(config_path = config_path, key = "audio") if config_path else None
        self.model = None
    
    @property
    def output_dim(self):
        raise NotImplementedError()

    def print_parameters(self):
        for i, (name, param) in enumerate(self.model.named_parameters()):
            print(f"{i} - {name}: {param.requires_grad}")
    
    def freeze_parameters(self, index : int = None):
        '''
        This method freezes the parameters of the encoder model.

        Args:
            index (int, optional): if specified, only the parameters up to this index (included) are frozen.
        '''
        for i, (_, param) in enumerate(self.model.named_parameters()):
            if index is None or i <= index:
                param.requires_grad = False

####################   CONFORMER   ######################

class ConformerEncoder(AudioEncoder, nn.Module):
    # https://pytorch.org/audio/stable/generated/torchaudio.models.Conformer.html#torchaudio.models.Conformer

    def __init__(self, config_path = "config.yml"):
        super().__init__('conformer', config_path)
        nn.Module.__init__(self)

        params : dict = self.loader.get_settings(["models", self.name])
        params["input_dim"] = self.loader.get_settings(["preprocess", "mel_spectogram", "n_mels"])
        self.input_dim = params["input_dim"]

        self.temporal_pooling = params.pop("temporal_pooling")
      
        self.model = Conformer(**params)
    
    @property
    def output_dim(self):
        return self.input_dim
    
    def forward(self, x : torch.Tensor): # (batch, time, input_dim) is the conformer input shape while (channel, n_mels, time) is the mel spectrogram shape
        out : torch.Tensor
        
        batch, _, _, time = x.size() # (batch, channel, n_mels, time)
        x = x.squeeze(1) # (batch, n_mels, time)
        x = x.transpose(1, 2) # (batch, time, n_mels)
        lenghts = torch.tensor([time] * batch).to(x.device) # lenghts of each sequence in the batch
        out, _ = self.model(x, lenghts) # output (B, T, input_dim)
        out = torch.mean(out, dim=1) if self.temporal_pooling else out # (batch, input_dim)
        out = F.gelu(out)
        return out


###############    HUBERT   ####################

class HubertEncoder(AudioEncoder, nn.Module):

    # https://huggingface.co/facebook/hubert-base-ls960 
    # https://huggingface.co/facebook/hubert-large-ll60k 

    def __init__(self, config_path = "config.yml"):
        super().__init__('hubert', config_path)
        nn.Module.__init__(self)

        settings = self.loader.get_settings(["models", self.name])

        if settings['model'] == 'base':
            self.model = HubertModel.from_pretrained("facebook/hubert-base-ls960")
            self._out = 768
        
        elif settings['model'] == 'large':
            self.model = AutoModel.from_pretrained("facebook/hubert-large-ll60k") 
            self._out = 1024
        
        self.temporal_pooling = settings["temporal_pooling"]
        self.norm = nn.LayerNorm(self.output_dim)
        
    
    @property
    def output_dim(self):
        return self._out

    
    def forward(self, x : torch.Tensor):    # x is a waveform (batch, channel, time). The model expects (batch, time)
        x = x.squeeze(1)    # (batch, time)
        out = self.model(x, output_hidden_states=True).hidden_states[0] # (batch, time, features) hidden layer at 0 level
        out = torch.mean(out, dim=1) if self.temporal_pooling else out
        out = F.gelu(self.norm(out))
        return out


####################    WAV2VEC    ####################

class Wav2Vec2Encoder(AudioEncoder, nn.Module):

    # https://huggingface.co/facebook/wav2vec2-base-960h 
    # https://huggingface.co/facebook/wav2vec2-large-960h

    def __init__(self, config_path = "config.yml"):
        super().__init__('wav2vec2', config_path)
        nn.Module.__init__(self)

        self.sample_rate = self.loader.get_settings(["preprocess", "waveform", "sample_rate"])
        settings = self.loader.get_settings(["models", self.name])

        if settings['model'] == 'base':
            self.processor = AutoProcessor.from_pretrained("facebook/wav2vec2-base-960h")
            self.model = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base-960h")
            self._out = 768
        
        elif settings['model'] == 'large':
            self.processor = AutoProcessor.from_pretrained("facebook/wav2vec2-large-960h")
            self.model = AutoModelForCTC.from_pretrained("facebook/wav2vec2-large-960h")
            self._out = 1024
        
        self.temporal_pooling = settings["temporal_pooling"]
        self.norm = nn.LayerNorm(self.output_dim)

    def forward(self, x : torch.Tensor):
        x = x.squeeze(1)
        x = self.processor(x, sampling_rate=self.sample_rate, return_tensors="pt")['input_values'][0]
        x = x.to(self.model.device)
        out = self.model(x, output_hidden_states=True).hidden_states[0] # (batch, time, features) hidden layer at 0 level
        out = torch.mean(out, dim=1) if self.temporal_pooling else out
        out = F.gelu(self.norm(out))
        return out # (batch, 768)

    @property
    def output_dim(self):
        return self._out
    

####################    ASD SPEAKER    ####################

class Audio_Block(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(Audio_Block, self).__init__()

        self.relu = nn.ReLU()

        self.m_3 = nn.Conv2d(in_channels, out_channels, kernel_size = (3, 1), padding = (1, 0), bias = False)
        self.bn_m_3 = nn.BatchNorm2d(out_channels, momentum = 0.01, eps = 0.001)
        self.t_3 = nn.Conv2d(out_channels, out_channels, kernel_size = (1, 3), padding = (0, 1), bias = False)
        self.bn_t_3 = nn.BatchNorm2d(out_channels, momentum = 0.01, eps = 0.001)
        
        self.m_5 = nn.Conv2d(in_channels, out_channels, kernel_size = (5, 1), padding = (2, 0), bias = False)
        self.bn_m_5 = nn.BatchNorm2d(out_channels, momentum = 0.01, eps = 0.001)
        self.t_5 = nn.Conv2d(out_channels, out_channels, kernel_size = (1, 5), padding = (0, 2), bias = False)
        self.bn_t_5 = nn.BatchNorm2d(out_channels, momentum = 0.01, eps = 0.001)
        
        self.last = nn.Conv2d(out_channels, out_channels, kernel_size = (1, 1), padding = (0, 0), bias = False)
        self.bn_last = nn.BatchNorm2d(out_channels, momentum = 0.01, eps = 0.001)

    def forward(self, x):

        x_3 = self.relu(self.bn_m_3(self.m_3(x)))
        x_3 = self.relu(self.bn_t_3(self.t_3(x_3)))

        x_5 = self.relu(self.bn_m_5(self.m_5(x)))
        x_5 = self.relu(self.bn_t_5(self.t_5(x_5)))

        x = x_3 + x_5
        x = self.relu(self.bn_last(self.last(x)))

        return x

class ASDEncoder(AudioEncoder, nn.Module):
    
    def __init__(self, _ = None):
        super().__init__('asd')
        nn.Module.__init__(self)
        
        self.block1 = Audio_Block(1, 32)
        self.pool1 = nn.MaxPool3d(kernel_size = (1, 1, 3), stride = (1, 1, 2), padding = (0, 0, 1))

        self.block2 = Audio_Block(32, 64)
        self.pool2 = nn.MaxPool3d(kernel_size = (1, 1, 3), stride = (1, 1, 2), padding = (0, 0, 1))

        self.block3 = Audio_Block(64, 128)
        self.pool3 = nn.MaxPool3d(kernel_size = (1, 1, 3), stride = (1, 1, 2), padding = (0, 0, 1))

        self.block4 = Audio_Block(128, 256)
        self.pool4 = nn.MaxPool3d(kernel_size = (1, 1, 3), stride = (1, 1, 2), padding = (0, 0, 1))
        
        self.block5 = Audio_Block(256, 512)
        self.pool5 = nn.MaxPool3d(kernel_size = (1, 1, 3), stride = (1, 1, 2), padding = (0, 0, 1))

        self.block6 = Audio_Block(512, 768)
        self.norm = nn.LayerNorm(self.output_dim)

        self.__init_weight()
            
    def forward(self, x: torch.Tensor): # expects (batch, channel, mfcc, time)
        x = self.block1(x)
        x = self.pool1(x)
        x = self.block2(x)
        x = self.pool2(x)
        x = self.block3(x)
        x = self.pool3(x)
        x = self.block4(x)
        x = self.pool4(x)
        x = self.block5(x)
        x = self.pool5(x)
        x = self.block6(x)
        x = torch.mean(x, dim = 2, keepdim = False)
        x = x.squeeze(2).transpose(1, 2)
        x = torch.mean(x, dim = 1, keepdim = False)
        x = F.gelu(self.norm(x))
        return x

    def __init_weight(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                torch.nn.init.kaiming_normal_(m.weight)
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

    @property
    def output_dim(self):
        return 768


###################################################################################
# -------------------------- NVIDIA AVLM Audio Encoder -------------------------- #
###################################################################################

class PromptedAudioEncoder(nn.Module):
    '''
    This class integrates the VPT (Visual Prompt Tuning) technique, in both its versions (Shallow and Deep)
    into the architecture of the Whisper's audio encoder.

    Useful links:
    - https://arxiv.org/pdf/2203.12119
    - https://github.com/huggingface/transformers/blob/95754b47a6d4fbdad3440a45762531e8c471c528/src/transformers/models/whisper/modeling_whisper.py#L572 (see the WhisperEncoder class)
    '''
    def __init__(self, encoder, vpt_type, num_prompts, prompt_dim):
        '''
        Args:
            encoder (nn.Module): the encoder where to integrate the VPT technique.
            vpt_type (string): VPT version ("shallow" or "deep").
            num_prompts (int): number of prompts.
            prompt_dim (int): dimension of each prompt.
        '''
        super().__init__()
        self.encoder = encoder
        self.vpt_type = vpt_type
        self.num_prompts = num_prompts
        self.audio_prompt = None
        num_layers = len(self.encoder.layers) # number of Encoder blocks/layers

        # Prompt initialization:
        # - as specified by the VPT authors, each prompt is randomly initialized with xavier uniform initialization scheme 
        # - It takes place only once: when the current nn.Module object is created for the first time
        if self.vpt_type == "shallow":
            self.audio_prompt = nn.Parameter(
                nn.init.xavier_uniform_(
                    torch.empty((1, self.num_prompts, prompt_dim))
                ) 
            )
        elif self.vpt_type == "deep":
            self.audio_prompt = nn.ParameterList([
                nn.Parameter(
                    nn.init.xavier_uniform_(
                        torch.empty((1, self.num_prompts, prompt_dim))
                    ) 
                )
                for _ in range(num_layers)
            ])

    def forward(self, x):
        """
        To inspect the full Whisper encoder architecture, you can run:

        ```python
        for name, module in self.encoder.named_modules():
            print(name)
        ```

        Args:
            x (torch.Tensor):
                Log-Mel spectrogram tensor of shape (B, 128, T_mel), where:
                - B is the batch size,
                - 128 is the number of Mel frequency bins,
                - T_mel is the number of temporal spectrogram frames.
                The input is assumed to be produced according to the Whisper
                preprocessing pipeline.

        Returns:
            BaseModelOutput:
                A structured output containing:

                - **last_hidden_state** (torch.Tensor of shape (B, T, C)):
                  The hidden representations produced by the last encoder layer,
                  where:
                  - T is the temporal sequence length after Whisper's internal
                    downsampling,
                  - C = 1280 is the audio embedding dimension.

                  If Audio Prompt Tuning (APT) is enabled, the prompt tokens are
                  used internally to condition the encoder but are removed from
                  the returned output, so that each token in `last_hidden_state`
                  corresponds to a real temporal segment of the input audio.
        """
        target_dtype = next(self.encoder.parameters()).dtype
        target_device = next(self.encoder.parameters()).device

        x = x.to(device = target_device, dtype = target_dtype)

        # NOTE: The following lines of code are the essential ones with respect to the entire forward method
        # of the github link.
        # Indeed:
        # - self.encoder.config.output_attentions = False
        # - self.config.output_hidden_states = False
        # - self.encoder.config.use_return_dict = True
        # - self.encoder.dropout = 0.0
        # - self.encoder.training = False

        input_embeds = nn.functional.gelu(self.encoder.conv1(x))
        input_embeds = nn.functional.gelu(self.encoder.conv2(input_embeds))
        input_embeds = input_embeds.permute(0, 2, 1)  # (B, C, T) -> (B, T, C)

        # Positional embeddings computation
        embed_pos = self.encoder.embed_positions.weight

        hidden_states = input_embeds + embed_pos

        B, T, _ = hidden_states.shape

        # ---- VPT Shallow ----
        if self.vpt_type == "shallow":
            prompt = self.audio_prompt.expand(B, -1, -1).to(dtype = target_dtype)
            hidden_states = torch.cat([prompt, hidden_states], dim=1)

        for i, layer in enumerate(self.encoder.layers):

            # ---- VPT Deep ----
            if self.vpt_type == "deep":
                prompt = self.audio_prompt[i].expand(B, -1, -1).to(dtype = target_dtype)

                # Ignore the previous prompts (avoiding their accumulation at each iteration)
                if i > 0:
                    hidden_states = hidden_states[:, self.num_prompts:, :]

                hidden_states = torch.cat([prompt, hidden_states], dim=1)

            hidden_states = layer(
                hidden_states,
                attention_mask=None
            )[0]

        hidden_states = self.encoder.layer_norm(hidden_states)

        if self.num_prompts > 0:
            hidden_states = hidden_states[:, self.num_prompts:, :] # to ignore the prompts

        out = BaseModelOutput(last_hidden_state=hidden_states)

        return out 

class NvidiaAVLMAudioEncoder(AudioEncoder, nn.Module):
    '''
    Pre-trained audio encoder from the NVIDIA AVLM model.
    It is the same encoder employed in Whisper Large v3, available on Hugging Face.
    
    The model currently defined is enriched with Global Average Pooling (optional), Layer Norm and GELU.
    
    Moreover, the current class allows to freeze the encoder weights or to apply adaptation techniques
    according to the desired configuration.

    Useful links:
    - https://docs.nvidia.com/nemo-framework/user-guide/latest/vlms/avlm.html
    - https://huggingface.co/openai/whisper-large-v3
    - https://huggingface.co/docs/peft/developer_guides/lora (see "QLoRA-style training" section).
    '''

    def __init__(self, config_path: str = "config.yml"):
        super().__init__('nvidiaAudioEnc', config_path)
        nn.Module.__init__(self)

        # Get the info about the pre-process phase
        self.sample_rate = self.loader.get_settings(["preprocess", "waveform", "sample_rate"])
        
        # Get the info about the current model
        settings : dict = self.loader.get_settings(["models", self.name])
        self._output_dim = settings["output_dim"] # encoder output (i.e. audio embedding) dimensionality = 1280
        self.temporal_pooling = settings["temporal_pooling"] # true if Global Average Pooling is requested
        self.fine_tuning = settings["fine_tuning"].lower() # specify the fine_tuning technique (None if no adaptation is required)
        
        self.norm = nn.LayerNorm(self._output_dim)

        # Load the pre-trained Whisper audio encoder
        self.model = AutoModel.from_pretrained("openai/whisper-large-v3").encoder

        # Load the Whisper processor
        # It is necessary to pre-process the raw audio signal into the corresponding Mel spectrogram
        # Indeed, Whisper receives in input a Mel spectrogram
        self.processor = AutoProcessor.from_pretrained("openai/whisper-large-v3")

        # Freeze the model parameters if required, otherwise performs
        # adaptation according to the specified configuration
        match self.fine_tuning:
            case "lora":
                lora : dict = settings["lora"]
                lora_config = LoraConfig(
                    r=lora["r"],
                    lora_alpha=lora["alpha"],
                    target_modules=lora["target_modules"]
                )
                self.model = get_peft_model(self.model, lora_config) # apply LoRA to the encoder model
            
            case "vpt":
                # VPT (or APT, in this case) exists in two variants
                # - Shallow: the prompts are prepended to the encoder first layer's input only
                # - Deep: the prompts are prepended to each encoder layer’s input

                vpt : dict = settings["vpt"]
                vpt_type = vpt["type"].lower()  # "shallow" or "deep"
                num_prompts = vpt["num_prompts"]
                prompt_dim = self._output_dim

                # Freeze Whisper's original weights
                self.freeze_parameters()

                self.model = PromptedAudioEncoder(self.model, vpt_type, num_prompts, prompt_dim)

            case "none":
                self.freeze_parameters()

    @property
    def output_dim(self):
        return self._output_dim

    def forward(self, x: torch.Tensor):
        '''
        This method:
        - further processes the pre-processed (resampled and fixed in length) audio signal;
        - computes the corresponding Mel spectrogram; 
        - computes the audio embedding corresponding to the Mel spectrogram;
        - performs Global Average Pooling (optional);
        - performs Layer Normalization, followed by GELU activation function.

        Args:
            x (torch.Tensor): the pre-processed audio signal; it is a tensor of shape (B, C=1, T) or (B, T), 
            where T is the number of audio samples.

        Returns:
            torch.Tensor: tensor of shape (B, T', 1280) when Global Average Pooling is not requested, (B, 1280) otherwise.
        '''
        # The Whisper processor expects a batch of 1D tensors
        if x.ndim == 3:
            x = x.squeeze(1)

        # Hugging Face processors work better on lists of numpy arrays
        # Thus, move tensors to CPU and convert to a list of 1D NumPy arrays for batch processing
        x_list = [sample.cpu().numpy() for sample in x]

        # Log-Mel spectrogram construction
        x_mel = self.processor(
            x_list,
            sampling_rate=self.sample_rate,
            return_tensors="pt",    # the pre-processing result is a PyTorch tensor 
            padding="max_length",   # optional thanks to the pre-processing in datasets\CremaDataset.py
            truncation=True         # optional thanks to the pre-processing in datasets\CremaDataset.py
        ).input_features
        # tensor of shape (B, 128, T_mel), where:
        # - 128 is the number of Mel frequency bins
        # - T_mel = 3000 is the number of spectrogram segments 

        # NOTE: The remaining configuration info, specified by the NVIDIA user guide, (window_stride, 
        # encoder_down_sampling) are implicitly managed by the Whisper model

        # Audio Encoder output
        if self.fine_tuning == "vpt":
            out = self.model(x_mel).last_hidden_state
        else:
            prm = next(self.model.parameters())
            target_device = prm.device
            target_dtype = prm.dtype # useful in case of the peft and transformers libraries updates
            x_mel = x_mel.to(device=target_device, dtype=target_dtype) # load the input into the device memory, where the model is stored
            out = self.model(input_features=x_mel).last_hidden_state    # tensor of shape (B, T'=T_mel/2, 1280)

        # Global Average Pooling
        if self.temporal_pooling:
            out = torch.mean(out, dim=1) # tensor of shape (B, 1280): the temporal dimension is implicitly squeezed
        
        out = out.to(dtype=self.norm.weight.dtype) # useful in case of the peft and transformers libraries updates

        # Layer Normalization and GELU
        out = F.gelu(self.norm(out))

        return out



if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    config_path = 'conf/config.yml'

    # -------- NvidiaAVLMAudioEncoder model test code --------
    model = NvidiaAVLMAudioEncoder(config_path)
    model.to(device)

    model.print_parameters() # Expected result: "False" for each parameter (i.e. weights tensor) if freeze = True

    sample_rate = 16000 # Hz
    fixed_time = 30 # sec
    B = 1
    C = 1
    T = sample_rate * fixed_time

    x = torch.randn(B, C, T)
    out = model(x)
    print(f"\nOutput Embedding Shape: {out.shape}") # Expected result: torch.Size([1, 1280])
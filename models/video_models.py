import torch.nn as nn
import torch
import torchvision
import torch.nn as nn
from utils.yaml_loader import YAMLLoader
import torch.nn.functional as F
from transformers import CLIPVisionModel, CLIPImageProcessor
from transformers.modeling_outputs import BaseModelOutputWithPooling
from peft import LoraConfig, get_peft_model, PrefixTuningConfig, PromptTuningConfig

__all__ = ["SlowFastEncoder", "ResNet3DEncoder", "R2Plus1DEncoder", "ConvNeXtEncoder", "SwinEncoder", "NvidiaAVLMVideoEncoder"]


class VideoEncoder():

    def __init__(self, name : str, config_path : str = "config.yml"):
        self.name = name
        self.loader = YAMLLoader(config_path = config_path, key = "video")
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


################# SLOWFAST #################
class SlowFastEncoder(VideoEncoder, nn.Module):

    # https://github.com/facebookresearch/pytorchvideo/blob/main/pytorchvideo/models/hub/slowfast.py

    model_depth = {
        "50" : "slowfast_r50",
        "101" : "slowfast_r101",
        "101_50_50" : "slowfast_16x8_r101_50_50"
    }
    
    def __init__(self, config_path = "config.yml"):
        super().__init__("slowfast", config_path)
        nn.Module.__init__(self)

        params : dict = self.loader.get_settings([self.name, "params"])
        alpha = self.loader.get_settings([self.name, "preprocess", "alpha"])

        self.pathway = PackPathway(slowfast_alpha=alpha)
        self.model = torch.hub.load("facebookresearch/pytorchvideo", self.model_depth[params["model"]], pretrained=True)
        
        if params["temporal_pooling"]:
            self.pool = nn.AdaptiveAvgPool3d((1, 1, 1))
        else:
            self.pool = None
        
        self.norm = nn.LayerNorm(self.output_dim)

        head = True
        if not(params["head"]):
            self.model.blocks.pop(-1)
            head = False
        
        if head: return
        
        if not(params["slow_fast_concat"]):
            self.model.blocks.pop(-1)
            return
        
        if params["kernel_size_slow"] and params["kernel_size_fast"]:
            self.model.blocks[-1].pool = nn.ModuleList([
                nn.AvgPool3d(kernel_size=tuple(params["kernel_size_slow"]), stride=(1,1,1), padding=(0,0,0)),
                nn.AvgPool3d(kernel_size=tuple(params["kernel_size_fast"]), stride=(1,1,1), padding=(0,0,0))
            ])
    
    @property
    def output_dim(self):
        return 2304
    
    def forward(self, x : torch.Tensor): # slowfast expects a list of tensors with shape (B, C, T, H, W) and (B, C, T//SLOWFAST_ALPHA, H, W). x has shape (B, T, C, H, W)
        x = x.transpose(2, 1)
        x : list = self.pathway(x)
        out : torch.Tensor = self.model(x)    # (B, C, 1, H, W)
        if self.pool:
            out = self.pool(out) 
            out = out.view(out.size(0), -1) # (B, C)
        out = F.gelu(self.norm(out))
        return out

    
    
    
class PackPathway(torch.nn.Module):
    """
    Transform for converting video frames as a list of tensors. 
    """
    def __init__(self, slowfast_alpha: int = 4):
        super().__init__()
        self.slowfast_alpha = slowfast_alpha
        
    def forward(self, frames: torch.Tensor):
        fast_pathway = frames   # Shape: (B, C, T, H, W)
        # Perform temporal sampling from the fast pathway.
        slow_pathway = torch.index_select(
            frames,
            2,
            torch.linspace(
                0, frames.shape[2] - 1, frames.shape[2] // self.slowfast_alpha
            ).long().to(frames.device), # Shape: (B, C, T//SLOWFAST_ALPHA, H, W)
        )
        frame_list = [slow_pathway, fast_pathway]
        return frame_list





##################### RESNET3D #####################

class ResNet3DEncoder(VideoEncoder, nn.Module):

    # https://github.com/facebookresearch/pytorchvideo/blob/main/pytorchvideo/models/hub/resnet.py

    def __init__(self, config_path = "config.yml"):
        super().__init__("resnet3d", config_path)
        nn.Module.__init__(self)

        params : dict = self.loader.get_settings([self.name, "params"])
        self.model = torch.hub.load("facebookresearch/pytorchvideo", "slow_r50", pretrained = True)

        if not(params["head"]):
            self.model.blocks.pop(-1)
        
        if params["temporal_pooling"]:
            self.pool = nn.AdaptiveAvgPool3d((1, 1, 1))
        else:
            self.pool = None
        
        self.norm = nn.LayerNorm(self.output_dim)

        
    def forward(self, x: torch.Tensor) -> torch.Tensor: # resnet3d expects (B, C, T, H, W). x has shape (B, T, C, H, W)
        x = x.transpose(2, 1)
        out : torch.Tensor = self.model(x) 
        if self.pool:
            out = self.pool(out) 
            out = out.view(out.size(0), -1) # (B, C)
        out = F.gelu(self.norm(out))
        return out

    @property
    def output_dim(self):
        return 2048





##################### R2PLUS1D #####################

class R2Plus1DEncoder(VideoEncoder, nn.Module):

    # https://github.com/facebookresearch/pytorchvideo/blob/main/pytorchvideo/models/hub/r2plus1d.py

    def __init__(self, config_path = "config.yml"):
        super().__init__("r2plus1d", config_path)
        nn.Module.__init__(self)

        params : dict = self.loader.get_settings([self.name, "params"])
        self.model = torch.hub.load("facebookresearch/pytorchvideo", "r2plus1d_r50", pretrained = True)
       
        if params["temporal_pooling"]:
            self.pool = nn.AdaptiveAvgPool3d((1, 1, 1))
        else:
            self.pool = None

        if not(params["head"]):
            self.model.blocks.pop(-1)
        
        self.norm = nn.LayerNorm(self.output_dim)
        
        
    def forward(self, x: torch.Tensor) -> torch.Tensor: # r2plus1d expects (B, C, T, H, W). x has shape (B, T, C, H, W)
        x = x.transpose(2, 1)
        out : torch.Tensor = self.model(x)
        if self.pool:
            out = self.pool(out) 
            out = out.view(out.size(0), -1) # (B, C)
        out = F.gelu(self.norm(out))
        return out
    
    @property
    def output_dim(self):
        return 2048


###################### SWIN TRANSFORMER ######################

class SwinEncoder(VideoEncoder, nn.Module):
    
    # https://pytorch.org/vision/stable/models/video_swin_transformer.html


    def __init__(self, config_path = "config.yml"):
        super().__init__("swin3d", config_path)
        nn.Module.__init__(self)
  
        params : dict = self.loader.get_settings([self.name, "params"])

        models = torchvision.models.video
        if params["model"] == "tiny":
            self.model = models.swin3d_t(weights=models.Swin3D_T_Weights.DEFAULT)

        elif params["model"] == "small":
            self.model = models.swin3d_s(weights=models.Swin3D_S_Weights.DEFAULT)

        elif params["model"] == "base":
            weights = {
                "default" : models.Swin3D_B_Weights.DEFAULT,
                "kinetics-imagenets" : models.Swin3D_B_Weights.KINETICS400_IMAGENET22K_V1,
            }

            self.model = models.swin3d_b(weights=weights[params["weights"]])

        if not(params["head"]):
            self.model.head = nn.Identity()


    def forward(self, x: torch.Tensor) -> torch.Tensor: # swin3d expects (B, C, T, H, W). x has shape (B, T, C, H, W)
        x = x.transpose(2, 1)
        out = self.model(x)    # output shape: (B, C)
        return F.gelu(out)

    @property
    def output_dim(self):
        return 768


##################### CONVNEXT #####################

class ConvNeXtEncoder(VideoEncoder, nn.Module):
    
    # https://pytorch.org/vision/main/models/convnext.html


    def __init__(self, config_path = "config.yml"):
        super().__init__("convnext", config_path)
        nn.Module.__init__(self)

        params : dict = self.loader.get_settings([self.name, "params"])
        self.temporal_pooling = params["temporal_pooling"]

        models = torchvision.models
        if params["model"] == "tiny":
            self.model = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.DEFAULT)
            self.name = self.name + "_t"

        elif params["model"] == "small":
            self.model = models.convnext_small(weights=models.ConvNeXt_Small_Weights.DEFAULT)
            self.name = self.name + "_s"

        elif params["model"] == "base":
            self.model = models.convnext_base(weights=models.ConvNeXt_Base_Weights.DEFAULT)
            self.name = self.name + "_b"
        
        elif params["model"] == "large":
            self.model = models.convnext_large(weights=models.ConvNeXt_Large_Weights.DEFAULT)
            self.name = self.name + "_l"

        if not(params["head"]):
            self.model.classifier = nn.Identity()
        
        
        self.attn = nn.MultiheadAttention(self.output_dim, batch_first=True, **params['attention'])
        self.norm = nn.LayerNorm(self.output_dim)
        


    def forward(self, x: torch.Tensor) -> torch.Tensor: # convnext expects (B, C, H, W). x has shape (B, T, C, H, W)
        batch, time, channel, height, width = x.size()
        x = x.view(batch * time, channel, height, width)
        x = self.model(x) # (B*T, C, 1, 1)
        x = x.view(batch, time, x.size(1))
        x, _ = self.attn(x, x, x)   # (B, T, C)
        x = torch.mean(x, dim = 1) if self.temporal_pooling else x
        x = F.gelu(self.norm(x))
        return x
    
    @property
    def output_dim(self):
        return 768
    
###################################################################################
# -------------------------- NVIDIA AVLM Video Encoder -------------------------- #
###################################################################################

class PromptedVideoEncoder(nn.Module):
    '''
    This class integrates the VPT (Visual Prompt Tuning) technique, in both its versions (Shallow and Deep)
    into the architecture of the ViT encoder.

    Useful links:
    - https://arxiv.org/pdf/2203.12119
    - https://github.com/huggingface/transformers/blob/95754b47a6d4fbdad3440a45762531e8c471c528/src/transformers/models/clip/modeling_clip.py#L865 (see CLIPVisionModel and CLIPVisionTransformer classes)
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
        self.video_prompt = None
        num_layers = len(self.encoder.vision_model.encoder.layers) # number of Encoder blocks/layers

        # Prompt initialization:
        # - as specified by the VPT authors, each prompt is randomly initialized with xavier uniform initialization scheme 
        # - It takes place only once: when the current nn.Module object is created for the first time
        if self.vpt_type == "shallow":
            self.video_prompt = nn.Parameter(
                nn.init.xavier_uniform_(
                    torch.empty((1, self.num_prompts, prompt_dim))
                ) 
            )
        elif self.vpt_type == "deep":
            self.video_prompt = nn.ParameterList([
                nn.Parameter(
                    nn.init.xavier_uniform_(
                        torch.empty((1, self.num_prompts, prompt_dim))
                    ) 
                )
                for _ in range(num_layers)
            ])

    def forward(self, x):
        '''
        To inspect the full ViT architecture, you can run:

        ```python
        for name, module in self.encoder.named_modules():
            print(name)
        ```

        Args:
            x (torch.Tensor): pre-processed images' tensor of shape (B * T, C, H, W), where:
                - B is the batch size,
                - T is the number of video frames,
                - C is the number of channels,
                - H, W are the spatial dimensions.
                The input is assumed to be already resized and normalized according
                to the requirements of ViT-L/14-336.

        Returns:
            BaseModelOutputWithPooling: a structured output containing:
                
                - **last_hidden_state** (torch.Tensor` of shape (B * T, N, C')):
                  The hidden representations of all tokens produced by the last
                  transformer layer.  
                  N = 1 + num_prompts + num_patches, where:
                  - the first token corresponds to the CLS token,
                  - the optional prompt tokens (if VPT is enabled) are included,
                  - the remaining tokens correspond to image patch embeddings.

                - **pooler_output** (torch.Tensor` of shape (B * T, C')):
                  A global image representation obtained by selecting the CLS token
                  from the last hidden layer and applying the final layer normalization,
                  following the original CLIP vision encoder implementation.    
        '''
        target_dtype = next(self.encoder.parameters()).dtype
        target_device = next(self.encoder.parameters()).device

        x = x.to(device = target_device, dtype = target_dtype)

        # NOTE: The following lines of code are the essential ones with respect to the entire forward method
        # of the github link.
        # Indeed:
        # - self.encoder.config.output_attentions = False
        # - self.config.output_hidden_states = False
        # - self.encoder.config.use_return_dict = True

        # Patch Embedding + Positional Embedding + Normalization
        hidden_states = self.encoder.vision_model.embeddings(x)
        hidden_states = self.encoder.vision_model.pre_layrnorm(hidden_states) # (B, 577, 1024)
        B, N, C = hidden_states.shape # N = 1 (CLS) + num_patches, while C = prompt_dim (i.e. hidden_dim)

        # ---- VPT Shallow ----
        if self.vpt_type == "shallow":
            prompt = self.video_prompt.expand(B, -1, -1).to(dtype=target_dtype)
            cls_token = hidden_states[:, :1, :]
            patch_tokens = hidden_states[:, 1:, :]
            hidden_states = torch.cat([cls_token, prompt, patch_tokens], dim=1) # the prompts are interposed between the CLS token and the patches' embeddings (as specified by the authors)

        for i, layer in enumerate(self.encoder.vision_model.encoder.layers):
            
            # ---- VPT Deep ----
            if self.vpt_type == "deep":
                prompt = self.video_prompt[i].expand(B, -1, -1).to(dtype=target_dtype)
                cls_token = hidden_states[:, :1, :]

                # Ignore the previous prompts (avoiding their accumulation at each iteration)
                if i > 0:
                    patch_tokens = hidden_states[:, (1 + self.num_prompts):, :]
                else:
                    patch_tokens = hidden_states[:, 1:, :]

                hidden_states = torch.cat([cls_token, prompt, patch_tokens], dim=1)

            # Transformer Layer
            hidden_states = layer(hidden_states, attention_mask=None, causal_attention_mask=None)

        last_hidden_state = hidden_states # the prompts are included
        pooled_output = last_hidden_state[:, 0, :] # It is the embedding of the CLS token from the last hidden layer
        pooled_output = self.encoder.vision_model.post_layernorm(pooled_output)

        out = BaseModelOutputWithPooling(
            last_hidden_state = last_hidden_state,
            pooler_output = pooled_output
        )
        
        return out


class NvidiaAVLMVideoEncoder(VideoEncoder, nn.Module):
    '''
    Pre-trained video encoder from the NVIDIA AVLM model.
    It is the ViT-L/14-336 image encoder employed in CLIP, available on Hugging Face.

    The model currently defined is enriched with Global Average Pooling (optional), Layer Norm and GELU.

    Moreover, the current class allows to freeze the encoder weights or to apply adaptation techniques
    according to the desired configuration.
    
    Useful links:
    - https://docs.nvidia.com/nemo-framework/user-guide/latest/vlms/avlm.html
    - https://huggingface.co/openai/clip-vit-large-patch14-336
    - https://huggingface.co/docs/peft/developer_guides/lora (see "QLoRA-style training" section).
    '''
    def __init__(self, config_path: str = "config.yml"):
        super().__init__('nvidiaVideoEnc', config_path)
        nn.Module.__init__(self)

        # Get the configuration info
        params : dict = self.loader.get_settings([self.name, "params"])
        self._output_dim = params["output_dim"]
        self.temporal_pooling = params["temporal_pooling"] # true if Global Average Pooling is requested
        self.fine_tuning = params["fine_tuning"].lower() # specify the fine_tuning technique (None if no adaptation is required)

        self.norm = nn.LayerNorm(self.output_dim)

        # Load the pre-trained ViT-L/14 model
        try:
            self.model = CLIPVisionModel.from_pretrained(
                "openai/clip-vit-large-patch14-336",
                use_safetensors=True # to avoid security problems (ex. the execution of malitious code) during the model execution
            )
        except OSError:
            # The main branch of the repository has no safetensors file and the transformers automatic conversion no longer
            # works (the conversion bot account was renamed). The bot PR below contains the safetensors conversion of the same
            # pytorch_model.bin (all the 592 tensors are identical).
            print("[NvidiaAVLMVideoEncoder] safetensors not found on the main branch: loading the converted weights from refs/pr/20")
            self.model = CLIPVisionModel.from_pretrained(
                "openai/clip-vit-large-patch14-336",
                use_safetensors=True,
                revision="refs/pr/20"
            )
        
        # Load the corresponding processor
        self.processor = CLIPImageProcessor.from_pretrained("openai/clip-vit-large-patch14-336")

        # Freeze the model parameters if required, otherwise performs
        # adaptation according to the specified configuration
        match self.fine_tuning:
            case "lora":
                lora : dict = params["lora"]
                lora_config = LoraConfig(
                    r=lora["r"],
                    lora_alpha=lora["alpha"],
                    target_modules=lora["target_modules"]
                )
                self.model = get_peft_model(self.model, lora_config) # apply LoRA to the encoder model
            
            case "vpt":
                # VPT exists in two variants
                # - Shallow: the prompts are prepended to the encoder first layer's input only
                # - Deep: the prompts are prepended to each encoder layer’s input

                vpt : dict = params["vpt"]
                vpt_type = vpt["type"].lower()  # "shallow" or "deep"
                num_prompts = vpt["num_prompts"]
                prompt_dim = self._output_dim

                # Freeze ViT's original weights
                self.freeze_parameters()

                self.model = PromptedVideoEncoder(self.model, vpt_type, num_prompts, prompt_dim)

            case "none":
                self.freeze_parameters()

    @property
    def output_dim(self):
        return self._output_dim

    def forward(self, x: torch.Tensor):
        '''
        This method:
        - further processes the pre-processed video frames;
        - computes the feature vector for each frame;
        - performs Global Average Pooling (optional);
        - performs Layer Normalization, followed by GELU activation function.

        Args:
            x (torch.Tensor): it is a tensor of video frames; it has shape (B, T, C, H, W).
        
        Returns:
            torch.Tensor: tensor of shape (B, T, 1024) when Global Average Pooling is not requested, (B, 1024) otherwise.
        '''
        B, T, C, H, W = x.shape

        # ViT processes 2D images: we need to flatten B and T dimensions
        # (B, T, C, H, W) --> (B * T, C, H, W)
        x = x.view(B * T, C, H, W)

        # Video frames pre-processing
        # This stage guarantees input images of shape 336x336 (i.e. the dimension that ViT-L/14-336 wants)
        inputs = self.processor(
            images=x, 
            return_tensors="pt",
            do_resize=False,        # already defined by VideoPreProcesser in utils/preprocess
            do_rescale=False,       # already defined by VideoPreProcesser in utils/preprocess
            do_normalize=False      # already defined by VideoPreProcesser in utils/preprocess
        )

        # Feature extraction
        if self.fine_tuning == "vpt":
            outputs = self.model(inputs.pixel_values)
        else:
            prm = next(self.model.parameters())
            target_device = prm.device
            target_dtype = prm.dtype # useful in case of the peft and transformers libraries updates
            inputs = inputs.to(device = target_device, dtype = target_dtype)
            outputs = self.model(pixel_values=inputs.pixel_values)
        
        # With respect to the emotion and gender recognition tasks,
        # a global representation of each video frame is sufficient
        # Thus, we consider the pooler_output output returned by the model:
        # in the case of CLIP vision encoder, pooler_output takes the embedding of the first special CLS token 
        # from the last_hidden_state, and applies a layernorm to it  as seen in the following link
        # https://github.com/huggingface/transformers/blob/95754b47a6d4fbdad3440a45762531e8c471c528/src/transformers/models/clip/modeling_clip.py#L865.
        # On the other hand, if segmentation (or object identification) is the task of interest, 
        # it is necessary a feature vector for each patch. 
        # In this scenarion the last_hidden_state output is the one to consider
        out = outputs.pooler_output # (B*T, 1024)
            
        out = out.view(B, T, -1) # (B, T, 1024)

        # Global Average Pooling
        if self.temporal_pooling:
            out = torch.mean(out, dim=1) # tensor of shape (B, 1024): the temporal dimension is implicitly squeezed
        
        out = out.to(dtype=self.norm.weight.dtype) # useful in case of the peft and transformers libraries updates

        # Layer Normalization and GELU
        out = F.gelu(self.norm(out))

        return out


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    config_path = 'conf/config.yml'

    # -------- NvidiaAVLMVideoEncoder model test code --------
    model = NvidiaAVLMVideoEncoder(config_path)
    model.to(device)

    model.print_parameters() # Expected result: "False" for each parameter (i.e. weights tensor) if freeze = True

    # NOTE: ViT wants input images with pixels in [0,1] --> we generate random values with torch.rand (not torch.randn)
    x = torch.rand(1, 2, 3, 336, 336).to(device) # B=1 video, T=2 frames, C=3 channels, H=336, W=336

    output = model(x)
    print(f"\nOutput Embedding Shape: {output.shape}") # Expected result: torch.Size([1, 1024])
        
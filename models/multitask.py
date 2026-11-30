import lightning as pl 
import torch
import torch.nn as nn
import torchmetrics.classification as c_metrics
from utils.yaml_loader import YAMLLoader
from torchvision.ops import MLP
import torch.nn.functional as F
from utils.misc import Tasks, create_hidden_channels_MLP, make_resnet_blocks
from utils.confusion_matrix import BinaryConfusionMatrixMetric, MultiClassConfusionMatrixMetric
from multipledispatch import dispatch
from types import NoneType
from utils.batch_log import BatchLog
from typing import Dict
from utils.gradnorm import GradNormLoss
from models.resnet_block import ResnetBasic


class MultiTask(pl.LightningModule):
    '''
    This class defines the multitask architecture.
    '''
    
    def __init__(self, *, video : object, audio : object, config_path : str, dataset : object, **kwargs):
        '''
        This constructor instantiates a multitask model.

        Args:
            video (object): the video encoder class.
            audio (object): the audio encoder class.
            config_path (str): the sub configuration file path.
            dataset (object): the dataset class.
        '''
        super(MultiTask, self).__init__()
        
        # Get the info about the multimodal model (contained into the sub configuration file)
        self.loader = YAMLLoader(config_path=config_path, key="multimodal")

        # Audio and video encoders
        # The following two lines lead to a flexible management of the architecture,
        # making it multimodal or monomodal, according to "audio" and "video" parameters (in the constructor)
        self.audio_encoder = audio(config_path) if audio else None
        self.video_encoder = video(config_path) if video else None

        #########################################################################
        # -------------------------- Emotion metrics -------------------------- #
        #########################################################################

        emo_classes = len(dataset.emotion_labels)
        emo_labels = list(dataset.emotion_labels.keys())
        self.emo_train_accuracy = c_metrics.Accuracy(task=Tasks.EMOTION.value, num_classes=emo_classes, top_k=1)
        self.emo_val_accuracy = c_metrics.Accuracy(task=Tasks.EMOTION.value, num_classes=emo_classes, top_k=1)
        self.emo_test_accuracy = c_metrics.Accuracy(task=Tasks.EMOTION.value, num_classes=emo_classes, top_k=1)
        self.emo_confusion_matrix = MultiClassConfusionMatrixMetric(num_classes=emo_classes, labels=emo_labels)

        # Test metrics
        self.emo_f1_score_micro = c_metrics.F1Score(task=Tasks.EMOTION.value, num_classes=emo_classes, average='micro')
        self.emo_f1_score_macro = c_metrics.F1Score(task=Tasks.EMOTION.value, num_classes=emo_classes, average="macro")
        self.emo_precision_micro = c_metrics.Precision(task=Tasks.EMOTION.value, num_classes=emo_classes, average="micro")
        self.emo_precision_macro = c_metrics.Precision(task=Tasks.EMOTION.value, num_classes=emo_classes, average="macro")
        self.emo_recall_micro = c_metrics.Recall(task=Tasks.EMOTION.value, num_classes=emo_classes, average="micro")
        self.emo_recall_macro = c_metrics.Recall(task=Tasks.EMOTION.value, num_classes=emo_classes, average="macro")
        self.emo_war = c_metrics.Recall(task=Tasks.EMOTION.value, num_classes=emo_classes, average="weighted")

        ########################################################################
        # -------------------------- Gender metrics -------------------------- #
        ########################################################################

        gen_classes = 2
        gen_labels = list(dataset.gender_labels.keys()) 
        self.gen_train_accuracy = c_metrics.Accuracy(task=Tasks.GENDER.value)
        self.gen_val_accuracy = c_metrics.Accuracy(task=Tasks.GENDER.value)
        self.gen_test_accuracy = c_metrics.Accuracy(task=Tasks.GENDER.value)
        # NOTE: with task="binary" torchmetrics ignores `average` and returns the metric of the positive class (Female):
        # F1/precision/recall (UAR, WAR) of the gender are computed as multiclass metrics over the 2 classes instead
        self.gen_confusion_matrix = BinaryConfusionMatrixMetric(labels=gen_labels)

        # Test metrics
        self.gen_f1_score_micro = c_metrics.F1Score(task="multiclass", num_classes=2, average='micro')
        self.gen_f1_score_macro = c_metrics.F1Score(task="multiclass", num_classes=2, average="macro")
        self.gen_precision_micro = c_metrics.Precision(task="multiclass", num_classes=2, average="micro")
        self.gen_precision_macro = c_metrics.Precision(task="multiclass", num_classes=2, average="macro")
        self.gen_recall_micro = c_metrics.Recall(task="multiclass", num_classes=2, average="micro")
        self.gen_recall_macro = c_metrics.Recall(task="multiclass", num_classes=2, average="macro")
        self.gen_war = c_metrics.Recall(task="multiclass", num_classes=2, average="weighted")

        ##############################################################
        # -------------------------- Loss -------------------------- #
        ##############################################################

        self.criterion = nn.CrossEntropyLoss()

        ######################################################################
        # -------------------------- Architecture -------------------------- #
        ######################################################################
        
        if self.audio_encoder and self.video_encoder:
            in_channels = self.audio_encoder.output_dim + self.video_encoder.output_dim
        elif self.audio_encoder:
            in_channels = self.audio_encoder.output_dim
        else:
            in_channels = self.video_encoder.output_dim
        
        params = self.loader.get_settings(["MLP"]) # MLP architecture parameters
        params = self.loader.convert_to_obj(params=params)
        self.soft_sharing = SoftSharing(in_channels, emo_classes, gen_classes, params) 

        ##################################################################
        # -------------------------- GradNorm -------------------------- #
        ##################################################################

        self.automatic_optimization = False
        params = self.loader.get_settings(["gradnorm"])
        self.gradnorm = GradNormLoss(**params, device=self.device)

        # Store the constructor's input parameters within the model checkpoint, 
        # which simplifies model re-instantiation after training.
        self.save_hyperparameters()

        # self._batch_log = BatchLog(num_classes=num_classes)


    # NOTE: the @dispatch decorator select the correct forward version on the base of the runtime arguments
    @dispatch(torch.Tensor, torch.Tensor)
    def forward(self, x_video : torch.Tensor, x_audio : torch.Tensor) -> Dict[str, torch.Tensor]:
        '''
        This method computes the output of the multimodal model.
        '''
        x_audio = self.audio_encoder(x_audio)
        x_video = self.video_encoder(x_video)
        x_concat = torch.cat((x_video, x_audio), dim=-1) # (batch, concat_features)
        logits : dict = self.soft_sharing(x_concat)
        return logits
    
    @dispatch(torch.Tensor, NoneType)
    def forward(self, x_video : torch.Tensor, _) -> Dict[str, torch.Tensor]:
        '''
        This method computes the output of the unimodal (only video) model.
        '''
        x_video = self.video_encoder(x_video)   # (batch, features)
        logits : dict = self.soft_sharing(x_video)
        return logits
    
    @dispatch(NoneType, torch.Tensor)
    def forward(self, _, x_audio : torch.Tensor) -> Dict[str, torch.Tensor]:
        '''
        This method computes the output of the unimodal (only audio) model.
        '''
        x_audio = self.audio_encoder(x_audio) # (batch, features)
        logits : dict = self.soft_sharing(x_audio)
        return logits
    

    def register(self, losses : Dict[str, torch.Tensor], preds : Dict[str, torch.Tensor], labels : tuple, stage : str, **kwargs):
        '''
        This method manages logging and performance metrics refreshing.
        '''
        emotion, _, gender = labels
        
        self.log(f"{stage}_emo_loss", losses['emotion'], **kwargs)
        self.log(f"{stage}_gen_loss", losses['gender'], **kwargs)
        self.log(f"{stage}_MT_loss", losses['MT'], prog_bar=True, **kwargs)
        self.log(f"{stage}_w_emotion", self.gradnorm.weights[0], **kwargs)
        self.log(f"{stage}_w_gender", self.gradnorm.weights[1], **kwargs)

        if stage == "train":
            self.emo_train_accuracy.update(preds['emotion'], emotion)
            self.gen_train_accuracy.update(preds['gender'], gender)
        
        elif stage == 'val':
            self.emo_val_accuracy.update(preds['emotion'], emotion)
            self.emo_confusion_matrix.update(preds['emotion'], emotion)
            self.gen_val_accuracy.update(preds['gender'], gender)
            self.gen_confusion_matrix.update(preds['gender'], gender)

        elif stage == 'test':
            self.emo_test_accuracy.update(preds['emotion'], emotion)
            self.emo_confusion_matrix.update(preds['emotion'], emotion)
            self.gen_test_accuracy.update(preds['gender'], gender)
            self.gen_confusion_matrix.update(preds['gender'], gender)

            self.emo_f1_score_micro.update(preds['emotion'], emotion)
            self.emo_f1_score_macro.update(preds['emotion'], emotion)
            self.emo_precision_micro.update(preds['emotion'], emotion)
            self.emo_precision_macro.update(preds['emotion'], emotion)
            self.emo_recall_micro.update(preds['emotion'], emotion)
            self.emo_recall_macro.update(preds['emotion'], emotion)
            self.emo_war.update(preds['emotion'], emotion)

            self.gen_f1_score_micro.update(preds['gender'], gender)
            self.gen_f1_score_macro.update(preds['gender'], gender)
            self.gen_precision_micro.update(preds['gender'], gender)
            self.gen_precision_macro.update(preds['gender'], gender)
            self.gen_recall_micro.update(preds['gender'], gender)
            self.gen_recall_macro.update(preds['gender'], gender)
            self.gen_war.update(preds['gender'], gender)


    def training_step(self, batch, batch_idx):
        x_video, x_audio, labels = batch
        x_video = None if not self.video_encoder else x_video
        x_audio = None if not self.audio_encoder else x_audio

        # Recover the optimizers defined in configure_optimizers()
        net_optimizer, gn_optimizer = self.optimizers() 
        net_optimizer : torch.optim.Optimizer # optimizer for the multitask network
        gn_optimizer : torch.optim.Optimizer # optimizer for GradNorm
        
        logits : dict = self(x_video, x_audio) # it is equivalent to self.forward(x_video, x_audio)
        losses : dict = self._get_loss(logits, labels)
        preds : dict = self._get_pred(logits)
        
        L = self.gradnorm(losses) # compute the overall/multitask loss (it is the weighted sum of the single-task losses)
        L = L / self.gradnorm.accumalate_grad_batches
        net_optimizer.zero_grad() # set the gradients from the previous batch to 0
        gn_optimizer.zero_grad()
        self.manual_backward(L, retain_graph=True) # compute the gradients (retain_graph=True retain the computed gradients in order to compute GradNorm gradients)
        self.gradnorm.compute_grad_norm(losses, self.soft_sharing.shared_layer, net_optimizer, gn_optimizer, batch_idx) # GradNorm algorithm execution

        # Release the references to the computational graph of this step (kept alive by retain_graph=True):
        # otherwise the graph, with all the encoders activations, survives until the next step and the GPU memory doubles.
        # It does not change the computation (GradNorm recomputes wL_t and L in the next forward).
        self.gradnorm.wL_t = None
        self.gradnorm.L = None
        L = L.detach()
        losses = {k: v.detach() for k, v in losses.items()}

        losses['MT'] = L # update the multitask loss
        self.register(losses, preds, labels, "train", on_step=False, on_epoch=True, logger=True)

        # self._batch_log(self.current_epoch, self.global_step, "train", label)

        # Debug: GPU memory in the first steps (it must not grow from one step to the next)
        if batch_idx < 3 and self.current_epoch == 0 and torch.cuda.is_available():
            print(f"\n[debug][train step {batch_idx}] GPU memory allocated: {torch.cuda.memory_allocated() / 2**30:.1f} GiB, "
                  f"peak: {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB | losses: { {k: round(v.item(), 4) for k, v in losses.items()} }")

        return L


    def validation_step(self, batch, batch_idx):
        x_video, x_audio, labels = batch
        x_video = None if not self.video_encoder else x_video
        x_audio = None if not self.audio_encoder else x_audio

        logits : dict = self(x_video, x_audio)
        losses : dict = self._get_loss(logits, labels)
        preds : dict = self._get_pred(logits)

        L = self.gradnorm(losses)
        L = L / self.gradnorm.accumalate_grad_batches
        losses['MT'] = L
        self.register(losses, preds, labels, "val", on_epoch=True)

        # self._batch_log(self.current_epoch, self.global_step, "val", label)

        return L


    def test_step(self, batch, batch_idx):
        x_video, x_audio, labels = batch
        x_video = None if not self.video_encoder else x_video
        x_audio = None if not self.audio_encoder else x_audio

        logits : dict = self(x_video, x_audio)
        losses : dict = self._get_loss(logits, labels)
        preds : dict = self._get_pred(logits)
        L = self.gradnorm(losses)
        L = L / self.gradnorm.accumalate_grad_batches
        losses['MT'] = L
        self.register(losses, preds, labels, "test", on_epoch=True)

        # self._batch_log(self.current_epoch, self.global_step, "test", label)

    
    def configure_optimizers(self):
        '''
        This method configures the optimizers used for the multitask network and the GradNorm algorithm.

        Returns:
            dict: the dictionary that stores info about the optimizer for the multitask network.
            dict: the dictionary that stores info about the optimizer for GradNorm.
        '''
        settings = self.loader.get_settings(["optimizer"])
        settings : dict = self.loader.convert_to_obj(params=settings)
        
        net_optimizer = settings.pop("name")
        net_optimizer = net_optimizer(params=self.parameters(), **settings)
        lr = settings["lr"] # learning rate

        settings = self.loader.get_settings(["scheduler"])
        settings : dict = self.loader.convert_to_obj(params=settings)

        if settings["name"]:
            scheduler = settings.pop("name")
            scheduler = scheduler(optimizer = net_optimizer, **settings)
            data = {
                "optimizer" : net_optimizer,
                "lr_scheduler" : {
                    "scheduler" : scheduler,
                    "monitor" : "val_MT_loss"
                }
            }
        
        gn_optimizer = torch.optim.AdamW([self.gradnorm.weights], lr=lr) # optimizer for GradNorm
        
        return data, {"optimizer" : gn_optimizer}
    
    def on_train_epoch_end(self):
        '''
        This method computes, stores and resets the training metrics for the gender and emotion recognition tasks.
        It is invoked after each training epoch.

        Returns:
            None.
        '''
        self.log("train_emo_accuracy", self.emo_train_accuracy.compute())
        self.log("train_gen_accuracy", self.gen_train_accuracy.compute())
        self.emo_train_accuracy.reset()
        self.gen_train_accuracy.reset()
        return super().on_train_epoch_end()
    
    def on_validation_epoch_start(self) -> None:
        self.emo_confusion_matrix.reset()
        self.gen_confusion_matrix.reset()
        return super().on_validation_epoch_start()
    
    def on_validation_epoch_end(self) -> None:
        scheduler = self.lr_schedulers()
        scheduler.step(self.trainer.callback_metrics["val_MT_loss"])    # https://lightning.ai/docs/pytorch/stable/common/optimization.html
        self.log("val_emo_accuracy", self.emo_val_accuracy.compute())
        self.log("val_gen_accuracy", self.gen_val_accuracy.compute())
        self.emo_val_accuracy.reset()
        self.gen_val_accuracy.reset()
        self._log_confusion_matrix('val')
        return super().on_validation_epoch_end() 
    
    def on_test_epoch_start(self) -> None:
        self.emo_confusion_matrix.reset()
        self.gen_confusion_matrix.reset()
        return super().on_test_epoch_start()
    
    def on_test_epoch_end(self) -> None:
        # self._batch_log.write_data(self.logger.log_dir)
        self.log("test_emo_accuracy", self.emo_test_accuracy.compute())
        self.log("test_emo_f1_score_micro", self.emo_f1_score_micro.compute())
        self.log("test_emo_f1_score_macro", self.emo_f1_score_macro.compute())
        self.log("test_emo_precision_micro", self.emo_precision_micro.compute())
        self.log("test_emo_precision_macro", self.emo_precision_macro.compute())
        self.log("test_emo_recall_micro_(WA)", self.emo_recall_micro.compute())
        self.log("test_emo_recall_macro_(UAR)", self.emo_recall_macro.compute())
        self.log("test_emo_WAR", self.emo_war.compute())

        self.log("test_gen_accuracy", self.gen_test_accuracy.compute())
        self.log("test_gen_f1_score_micro", self.gen_f1_score_micro.compute())
        self.log("test_gen_f1_score_macro", self.gen_f1_score_macro.compute())
        self.log("test_gen_precision_micro", self.gen_precision_micro.compute())
        self.log("test_gen_precision_macro", self.gen_precision_macro.compute())
        self.log("test_gen_recall_micro_(WA)", self.gen_recall_micro.compute())
        self.log("test_gen_recall_macro_(UAR)", self.gen_recall_macro.compute())
        self.log("test_gen_WAR", self.gen_war.compute())

        self.emo_test_accuracy.reset()
        self.emo_f1_score_micro.reset()
        self.emo_f1_score_macro.reset()
        self.emo_precision_micro.reset()
        self.emo_precision_macro.reset()
        self.emo_recall_micro.reset()
        self.emo_recall_macro.reset()
        self.emo_war.reset()

        self.gen_test_accuracy.reset()
        self.gen_f1_score_micro.reset()
        self.gen_f1_score_macro.reset()
        self.gen_precision_micro.reset()
        self.gen_precision_macro.reset()
        self.gen_recall_micro.reset()
        self.gen_recall_macro.reset()
        self.gen_war.reset()

        self._log_confusion_matrix('test')
        return super().on_test_epoch_end()

    def _log_confusion_matrix(self, stage):
        '''
        This method computes the confusion matrices accumulated during the current epoch 
        (validation or test) and logs them as images using the TensorBoard logger.

        Args:
            stage (string): Current stage of evaluation. Expected values are typically 'val' or 'test'.
        '''
        image = self.emo_confusion_matrix.compute()
        tb_logger = self.logger.experiment
        tb_logger.add_image(f"{stage}_emotion_confusion_matrix", image, self.global_step)

        image = self.gen_confusion_matrix.compute()
        tb_logger.add_image(f"{stage}_gender_confusion_matrix", image, self.global_step)

    def _get_pred(self, logits : dict):
        '''
        This method computes predicted class labels for each task from raw logits.

        Args:
            logits (dict): Dictionary containing raw logits for each task.

        Returns:
            dict: Dictionary containing predicted class indices for each task.
        '''
        prob = F.softmax(logits['emotion'], dim=-1) # tensor of shape (batch_size, num_classes), containing the predicted probabilities for each batch sample
        emotion = torch.argmax(prob, dim=1) # tensor of shape (batch_size,) containing the index of the max probability for each batch sample

        prob = F.softmax(logits['gender'], dim=-1) # tensor of shape (batch_size, 2)
        gender = torch.argmax(prob, dim=1)

        return {'emotion' : emotion, 'gender' : gender}

    
    def _get_loss(self, logits : dict, labels : tuple):
        '''
        This method computes the task-specific loss values for emotion and gender.

        Args:
            logits (dict): Dictionary containing raw logits for each task.
            labels (tuple): Tuple containing ground-truth labels for each task.

        Returns:
            dict: Dictionary containing the individual loss values.
        '''
        emotion, _, gender = labels # emotion and gender are tensors of shape (batch_size,)
        emo_loss = self.criterion(logits['emotion'], emotion)
        gen_loss = self.criterion(logits['gender'], gender)
        return {'emotion' : emo_loss, 'gender' : gen_loss}


    @property
    def encoders_name(self):
        video_name = self.video_encoder.name if self.video_encoder else None
        audio_name = self.audio_encoder.name if self.audio_encoder else None
        return video_name, audio_name
    
    @property
    def name(self):
        video_name = self.video_encoder.name if self.video_encoder else ''
        audio_name = self.audio_encoder.name if self.audio_encoder else ''
        kind_of_model = 'multimodal' if all([video_name, audio_name]) else 'monomodal'
        return f"{kind_of_model}/MT-{video_name}-{audio_name}"
    
        
    

class SoftSharing(nn.Module):

    def __init__(self, emb_dim : int, emo_classes : int, gen_classes : int, params : dict):
        super().__init__()

        self.shared_layer = nn.Linear(emb_dim, emb_dim)
        self.norm = nn.LayerNorm(emb_dim)
        self.emo_blocks, _ = make_resnet_blocks(emb_dim, 5)
        self.gen_blocks, out_channels = make_resnet_blocks(emb_dim, 5)
        self.pool = nn.AdaptiveAvgPool1d(1) # returns a tensor of shape (batch_size, channels, 1)

        params["in_channels"] = out_channels # set the MLP input channels

        # MLP for the emotion recognition task
        emo_params = params.copy()
        emo_params["hidden_channels"] = create_hidden_channels_MLP(out_channels, emo_classes, hidden_channels=emo_params["hidden_channels"])
        self.emo_mlp = MLP(**emo_params)

        # MLP for the gender recognition task
        gen_params = params.copy()
        gen_params["hidden_channels"] = create_hidden_channels_MLP(out_channels, gen_classes, hidden_channels=gen_params["hidden_channels"])
        self.gen_mlp = MLP(**gen_params)


    def forward(self, x : torch.Tensor):
        x = F.gelu(self.shared_layer(x))
        x = self.norm(x)
        x = x.unsqueeze(1)  # (batch, 1, E_av)
        x_emo : torch.Tensor = self.emo_blocks(x) # tensor of shape (batch, 768, E_av)
        x_gen : torch.Tensor = self.gen_blocks(x)
        x_emo = self.pool(x_emo).squeeze(-1) # tensor of shape (batch, 768)
        x_gen = self.pool(x_gen).squeeze(-1)
        emo_logits = self.emo_mlp(x_emo)
        gen_logits = self.gen_mlp(x_gen)
        return {'emotion' : emo_logits, 'gender' : gen_logits}


#####################################################################
# -------------------------- Hardsharing -------------------------- #
#####################################################################

# class MultiTask(pl.LightningModule):
    
#     def __init__(self, *, video : object, audio : object, config_path : str, dataset : object, **kwargs):
#         super(MultiTask, self).__init__()
        
#         self.loader = YAMLLoader(config_path=config_path, key="multimodal")

#         # audio and video encoders
#         self.audio_encoder = audio(config_path) if audio else None
#         self.video_encoder = video(config_path) if video else None

#         # EMOTION 
#         emo_classes = len(dataset.emotion_labels)
#         emo_labels = list(dataset.emotion_labels.keys())
#         self.emo_train_accuracy = c_metrics.Accuracy(task=Tasks.EMOTION.value, num_classes=emo_classes, top_k=1)
#         self.emo_val_accuracy = c_metrics.Accuracy(task=Tasks.EMOTION.value, num_classes=emo_classes, top_k=1)
#         self.emo_test_accuracy = c_metrics.Accuracy(task=Tasks.EMOTION.value, num_classes=emo_classes, top_k=1)
#         self.emo_confusion_matrix = MultiClassConfusionMatrixMetric(num_classes=emo_classes, labels=emo_labels)

#         # test metric
#         self.emo_f1_score_micro = c_metrics.F1Score(task=Tasks.EMOTION.value, num_classes=emo_classes, average='micro')
#         self.emo_f1_score_macro = c_metrics.F1Score(task=Tasks.EMOTION.value, num_classes=emo_classes, average="macro")
#         self.emo_precision_micro = c_metrics.Precision(task=Tasks.EMOTION.value, num_classes=emo_classes, average="micro")
#         self.emo_precision_macro = c_metrics.Precision(task=Tasks.EMOTION.value, num_classes=emo_classes, average="macro")
#         self.emo_recall_micro = c_metrics.Recall(task=Tasks.EMOTION.value, num_classes=emo_classes, average="micro")
#         self.emo_recall_macro = c_metrics.Recall(task=Tasks.EMOTION.value, num_classes=emo_classes, average="macro")
#         self.emo_war = c_metrics.Recall(task=Tasks.EMOTION.value, num_classes=emo_classes, average="weighted")

#         # GENDER
#         gen_classes = 2
#         gen_labels = list(dataset.gender_labels.keys()) 
#         self.gen_train_accuracy = c_metrics.Accuracy(task=Tasks.GENDER.value)
#         self.gen_val_accuracy = c_metrics.Accuracy(task=Tasks.GENDER.value)
#         self.gen_test_accuracy = c_metrics.Accuracy(task=Tasks.GENDER.value)
#         self.gen_confusion_matrix = BinaryConfusionMatrixMetric(labels=gen_labels)

#         # test metric
#         self.gen_f1_score_micro = c_metrics.F1Score(task=Tasks.GENDER.value, average='micro')
#         self.gen_f1_score_macro = c_metrics.F1Score(task=Tasks.GENDER.value, average="macro")
#         self.gen_precision_micro = c_metrics.Precision(task=Tasks.GENDER.value, average="micro")
#         self.gen_precision_macro = c_metrics.Precision(task=Tasks.GENDER.value, average="macro")
#         self.gen_recall_micro = c_metrics.Recall(task=Tasks.GENDER.value, average="micro")
#         self.gen_recall_macro = c_metrics.Recall(task=Tasks.GENDER.value, average="macro")
#         self.gen_war = c_metrics.Recall(task=Tasks.GENDER.value, average="weighted")

#         self.criterion = nn.CrossEntropyLoss()
        
#         # SHARED MLP
#         params = self.loader.get_settings(["MLP"])
#         params = self.loader.convert_to_obj(params=params)
        
#         if self.audio_encoder and self.video_encoder:
#             in_channels = self.audio_encoder.output_dim + self.video_encoder.output_dim
#         elif self.audio_encoder:
#             in_channels = self.audio_encoder.output_dim
#         else:
#             in_channels = self.video_encoder.output_dim

#         # MLP HEAD
#         self.mlp = HardSharing(in_channels, emo_classes, gen_classes, params)

#         # GRADNORM
#         self.automatic_optimization = False
#         params = self.loader.get_settings(["gradnorm"])
#         self.gradnorm = GradNormLoss(**params, device=self.device)

#         self.save_hyperparameters()
#         # self._batch_log = BatchLog(num_classes=num_classes)
        

#     @dispatch(torch.Tensor, torch.Tensor)
#     def forward(self, x_video : torch.Tensor, x_audio : torch.Tensor) -> Dict[str, torch.Tensor]:
#         x_audio = self.audio_encoder(x_audio)
#         x_video = self.video_encoder(x_video)
#         x_concat = torch.cat((x_video, x_audio), dim=-1) # (batch, concat_features)
#         logits : dict = self.mlp(x_concat)
#         return logits
    
#     @dispatch(torch.Tensor, NoneType)
#     def forward(self, x_video : torch.Tensor, _) -> Dict[str, torch.Tensor]:
#         x_video = self.video_encoder(x_video)   # (batch, features)
#         logits : dict = self.mlp(x_video)
#         return logits
    
#     @dispatch(NoneType, torch.Tensor)
#     def forward(self, _, x_audio : torch.Tensor) -> Dict[str, torch.Tensor]:
#         x_audio = self.audio_encoder(x_audio) # (batch, features)
#         logits : dict = self.mlp(x_audio)
#         return logits

    
#     def register(self, losses : Dict[str, torch.Tensor], preds : Dict[str, torch.Tensor], labels : tuple, stage : str, **kwargs):
#         emotion, _, gender = labels
        
#         self.log(f"{stage}_emo_loss", losses['emotion'], **kwargs)
#         self.log(f"{stage}_gen_loss", losses['gender'], **kwargs)
#         self.log(f"{stage}_MT_loss", losses['MT'], prog_bar=True, **kwargs)
#         self.log(f"{stage}_w_emotion", self.gradnorm.weights[0], **kwargs)
#         self.log(f"{stage}_w_gender", self.gradnorm.weights[1], **kwargs)

#         if stage == "train":
#             self.emo_train_accuracy.update(preds['emotion'], emotion)
#             self.gen_train_accuracy.update(preds['gender'], gender)
        
#         elif stage == 'val':
#             self.emo_val_accuracy.update(preds['emotion'], emotion)
#             self.emo_confusion_matrix.update(preds['emotion'], emotion)
#             self.gen_val_accuracy.update(preds['gender'], gender)
#             self.gen_confusion_matrix.update(preds['gender'], gender)

#         elif stage == 'test':
#             self.emo_test_accuracy.update(preds['emotion'], emotion)
#             self.emo_confusion_matrix.update(preds['emotion'], emotion)
#             self.gen_test_accuracy.update(preds['gender'], gender)
#             self.gen_confusion_matrix.update(preds['gender'], gender)

#             self.emo_f1_score_micro.update(preds['emotion'], emotion)
#             self.emo_f1_score_macro.update(preds['emotion'], emotion)
#             self.emo_precision_micro.update(preds['emotion'], emotion)
#             self.emo_precision_macro.update(preds['emotion'], emotion)
#             self.emo_recall_micro.update(preds['emotion'], emotion)
#             self.emo_recall_macro.update(preds['emotion'], emotion)
#             self.emo_war.update(preds['emotion'], emotion)

#             self.gen_f1_score_micro.update(preds['gender'], gender)
#             self.gen_f1_score_macro.update(preds['gender'], gender)
#             self.gen_precision_micro.update(preds['gender'], gender)
#             self.gen_precision_macro.update(preds['gender'], gender)
#             self.gen_recall_micro.update(preds['gender'], gender)
#             self.gen_recall_macro.update(preds['gender'], gender)
#             self.gen_war.update(preds['gender'], gender)


#     def training_step(self, batch, batch_idx):
#         x_video, x_audio, labels = batch
#         x_video = None if not self.video_encoder else x_video
#         x_audio = None if not self.audio_encoder else x_audio

#         net_optimizer, gn_optimizer = self.optimizers()
#         net_optimizer : torch.optim.Optimizer
#         gn_optimizer : torch.optim.Optimizer
        
#         logits : dict = self(x_video, x_audio)
#         losses : dict = self._get_loss(logits, labels)
#         preds : dict = self._get_pred(logits)
        
#         L = self.gradnorm(losses)
#         L = L / self.gradnorm.accumalate_grad_batches
#         net_optimizer.zero_grad()
#         gn_optimizer.zero_grad()
#         self.manual_backward(L, retain_graph=True)
#         self.gradnorm.compute_grad_norm(losses, self.mlp.shared, net_optimizer, gn_optimizer, batch_idx) # first layer of the shared MLP
#         losses['MT'] = L
#         self.register(losses, preds, labels, "train", on_step=False, on_epoch=True, logger=True)
        
#         # self._batch_log(self.current_epoch, self.global_step, "train", label)
#         return L


#     def validation_step(self, batch, batch_idx):
#         x_video, x_audio, labels = batch
#         x_video = None if not self.video_encoder else x_video
#         x_audio = None if not self.audio_encoder else x_audio
#         logits : dict = self(x_video, x_audio)
#         losses : dict = self._get_loss(logits, labels)
#         preds : dict = self._get_pred(logits)
#         L = self.gradnorm(losses)
#         L = L / self.gradnorm.accumalate_grad_batches
#         losses['MT'] = L
#         self.register(losses, preds, labels, "val", on_epoch=True)
#         # self._batch_log(self.current_epoch, self.global_step, "val", label)
#         return L


#     def test_step(self, batch, batch_idx):
#         x_video, x_audio, labels = batch
#         x_video = None if not self.video_encoder else x_video
#         x_audio = None if not self.audio_encoder else x_audio
#         logits : dict = self(x_video, x_audio)
#         losses : dict = self._get_loss(logits, labels)
#         preds : dict = self._get_pred(logits)
#         L = self.gradnorm(losses)
#         L = L / self.gradnorm.accumalate_grad_batches
#         losses['MT'] = L
#         self.register(losses, preds, labels, "test", on_epoch=True)
#         # self._batch_log(self.current_epoch, self.global_step, "test", label)

    
#     def configure_optimizers(self):
#         settings = self.loader.get_settings(["optimizer"])
#         settings : dict = self.loader.convert_to_obj(params=settings)
        
#         net_optimizer = settings.pop("name")
#         net_optimizer = net_optimizer(params=self.parameters(), **settings)
#         lr = settings["lr"]

#         settings = self.loader.get_settings(["scheduler"])
#         settings : dict = self.loader.convert_to_obj(params=settings)

#         if settings["name"]:
#             scheduler = settings.pop("name")
#             scheduler = scheduler(optimizer = net_optimizer, **settings)
#             data = {
#                 "optimizer" : net_optimizer,
#                 "lr_scheduler" : {
#                     "scheduler" : scheduler,
#                     "monitor" : "val_MT_loss"
#                 }
#             }
        
#         gn_optimizer = torch.optim.AdamW([self.gradnorm.weights], lr=lr)
        
#         return data, {"optimizer" : gn_optimizer}
    
#     def on_train_epoch_end(self):
#         self.log("train_emo_accuracy", self.emo_train_accuracy.compute())
#         self.log("train_gen_accuracy", self.gen_train_accuracy.compute())
#         self.emo_train_accuracy.reset()
#         self.gen_train_accuracy.reset()
#         return super().on_train_epoch_end()
    
#     def on_validation_epoch_start(self) -> None:
#         self.emo_confusion_matrix.reset()
#         self.gen_confusion_matrix.reset()
#         return super().on_validation_epoch_start()
    
#     def on_validation_epoch_end(self) -> None:
#         scheduler = self.lr_schedulers()
#         scheduler.step(self.trainer.callback_metrics["val_MT_loss"])    # https://lightning.ai/docs/pytorch/stable/common/optimization.html
#         self.log("val_emo_accuracy", self.emo_val_accuracy.compute())
#         self.log("val_gen_accuracy", self.gen_val_accuracy.compute())
#         self.emo_val_accuracy.reset()
#         self.gen_val_accuracy.reset()
#         self._log_confusion_matrix('val')
#         return super().on_validation_epoch_end() 
    
#     def on_test_epoch_start(self) -> None:
#         self.emo_confusion_matrix.reset()
#         self.gen_confusion_matrix.reset()
#         return super().on_test_epoch_start()
    
#     def on_test_epoch_end(self) -> None:
#         # self._batch_log.write_data(self.logger.log_dir)
#         self.log("test_emo_accuracy", self.emo_test_accuracy.compute())
#         self.log("test_emo_f1_score_micro", self.emo_f1_score_micro.compute())
#         self.log("test_emo_f1_score_macro", self.emo_f1_score_macro.compute())
#         self.log("test_emo_precision_micro", self.emo_precision_micro.compute())
#         self.log("test_emo_precision_macro", self.emo_precision_macro.compute())
#         self.log("test_emo_recall_micro_(WA)", self.emo_recall_micro.compute())
#         self.log("test_emo_recall_macro_(UAR)", self.emo_recall_macro.compute())
#         self.log("test_emo_WAR", self.emo_war.compute())

#         self.log("test_gen_accuracy", self.gen_test_accuracy.compute())
#         self.log("test_gen_f1_score_micro", self.gen_f1_score_micro.compute())
#         self.log("test_gen_f1_score_macro", self.gen_f1_score_macro.compute())
#         self.log("test_gen_precision_micro", self.gen_precision_micro.compute())
#         self.log("test_gen_precision_macro", self.gen_precision_macro.compute())
#         self.log("test_gen_recall_micro_(WA)", self.gen_recall_micro.compute())
#         self.log("test_gen_recall_macro_(UAR)", self.gen_recall_macro.compute())
#         self.log("test_gen_WAR", self.gen_war.compute())

#         self.emo_test_accuracy.reset()
#         self.emo_f1_score_micro.reset()
#         self.emo_f1_score_macro.reset()
#         self.emo_precision_micro.reset()
#         self.emo_precision_macro.reset()
#         self.emo_recall_micro.reset()
#         self.emo_recall_macro.reset()
#         self.emo_war.reset()

#         self.gen_test_accuracy.reset()
#         self.gen_f1_score_micro.reset()
#         self.gen_f1_score_macro.reset()
#         self.gen_precision_micro.reset()
#         self.gen_precision_macro.reset()
#         self.gen_recall_micro.reset()
#         self.gen_recall_macro.reset()
#         self.gen_war.reset()

#         self._log_confusion_matrix('test')
#         return super().on_test_epoch_end()

#     def _log_confusion_matrix(self, stage):
#         image = self.emo_confusion_matrix.compute()
#         tb_logger = self.logger.experiment
#         tb_logger.add_image(f"{stage}_emotion_confusion_matrix", image, self.global_step)

#         image = self.gen_confusion_matrix.compute()
#         tb_logger.add_image(f"{stage}_gender_confusion_matrix", image, self.global_step)

#     def _get_pred(self, logits : dict):
#         prob = F.softmax(logits['emotion'], dim=-1)
#         emotion = torch.argmax(prob, dim=1)
#         prob = F.softmax(logits['gender'], dim=-1)
#         gender = torch.argmax(prob, dim=1)
#         return {'emotion' : emotion, 'gender' : gender}

    
#     def _get_loss(self, logits : dict, labels : tuple):
#         emotion, _, gender = labels
#         emo_loss = self.criterion(logits['emotion'], emotion)
#         gen_loss = self.criterion(logits['gender'], gender)
#         return {'emotion' : emo_loss, 'gender' : gen_loss}


#     @property
#     def encoders_name(self):
#         video_name = self.video_encoder.name if self.video_encoder else None
#         audio_name = self.audio_encoder.name if self.audio_encoder else None
#         return video_name, audio_name
    
#     @property
#     def name(self):
#         video_name = self.video_encoder.name if self.video_encoder else ''
#         audio_name = self.audio_encoder.name if self.audio_encoder else ''
#         kind_of_model = 'multimodal' if all([video_name, audio_name]) else 'monomodal'
#         return f"{kind_of_model}/MT-{video_name}-{audio_name}"
    

# class HardSharing(nn.Module):

#     def __init__(self, in_channels : int, emo_classes : int, gen_classes : int, params : dict):
#         super().__init__()

#         self.shared = nn.Linear(in_channels, in_channels)
#         self.layer_norm = nn.LayerNorm(in_channels)

#         params["in_channels"] = in_channels

#         # EMOTION
#         emo_params = params.copy()
#         emo_params["hidden_channels"] = create_hidden_channels_MLP(in_channels, emo_classes, hidden_channels=emo_params["hidden_channels"], drop_first=True)
#         self.emotion = MLP(**emo_params)

#         # GENDER
#         gen_params = params.copy()
#         gen_params["hidden_channels"] = create_hidden_channels_MLP(in_channels, gen_classes, hidden_channels=gen_params["hidden_channels"], drop_first=True)
#         self.gender = MLP(**gen_params)

#     def forward(self, x : torch.Tensor):
#         x = F.gelu(self.shared(x))
#         x = self.layer_norm(x)
#         emo_logits = self.emotion(x)
#         gen_logits = self.gender(x)
#         return {'emotion' : emo_logits, 'gender' : gen_logits}
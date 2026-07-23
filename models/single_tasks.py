import lightning as pl 
import torch
import torch.nn as nn
import torchmetrics.classification as c_metrics
import torchmetrics.regression as r_metrics
from utils.yaml_loader import YAMLLoader
from torchvision.ops import MLP
import torch.nn.functional as F
from utils.misc import Tasks, create_hidden_channels_MLP
from utils.confusion_matrix import BinaryConfusionMatrixMetric, MultiClassConfusionMatrixMetric
from enum import Enum
from multipledispatch import dispatch
from types import NoneType
from utils.batch_log import BatchLog


class SingleTask(pl.LightningModule):
    '''
    This class defines the singletask architecture.
    '''
    
    def __init__(self, *, video : object, audio : object, config_path : str, task_type : Enum, dataset : object, **kwargs):
        '''
        This constructor instantiates a singletask model.

        Args:
            video (object): the video encoder class.
            audio (object): the audio encoder class.
            config_path (str): the sub configuration file path.
            task_type (Enum): the task we are interested in (EMOTION, AGE, or GENDER). 
                Determines the loss function, metrics, and labels to be used.
            dataset (object): the dataset class.         
        '''
        super(SingleTask, self).__init__()
        
        self.task_type : str = task_type.value
        self.loader = YAMLLoader(config_path=config_path, key="multimodal")

        # audio and video encoders
        self.audio_encoder = audio(config_path) if audio else None
        self.video_encoder = video(config_path) if video else None

        if self.task_type == Tasks.EMOTION.value:
            num_classes = len(dataset.emotion_labels)
            labels = list(dataset.emotion_labels.keys())

            # loss and evaluation metrics
            self.criterion = nn.CrossEntropyLoss()       
            self.train_accuracy = c_metrics.Accuracy(task=self.task_type, num_classes=num_classes, top_k=1)    
            self.val_accuracy = c_metrics.Accuracy(task=self.task_type, num_classes=num_classes, top_k=1)     
            self.test_accuracy = c_metrics.Accuracy(task=self.task_type, num_classes=num_classes, top_k=1)                                        
            self.confusion_matrix = MultiClassConfusionMatrixMetric(num_classes=num_classes, labels=labels)
            
            # test metric
            self.f1_score_micro = c_metrics.F1Score(task=self.task_type, num_classes=num_classes, average="micro")
            self.f1_score_macro = c_metrics.F1Score(task=self.task_type, num_classes=num_classes, average="macro")
            self.precision_micro = c_metrics.Precision(task=self.task_type, num_classes=num_classes, average="micro")
            self.precision_macro = c_metrics.Precision(task=self.task_type, num_classes=num_classes, average="macro")
            self.recall_micro = c_metrics.Recall(task=self.task_type, num_classes=num_classes, average="micro")
            self.recall_macro = c_metrics.Recall(task=self.task_type, num_classes=num_classes, average="macro")
            self.war = c_metrics.Recall(task=self.task_type, num_classes=num_classes, average="weighted")

            self._label_idx = 0
            self._step = self._classification_step

        elif self.task_type == Tasks.AGE.value:
            num_classes = 1                              

            # loss and evaluation metrics
            self.criterion = nn.L1Loss()                                               
            self.mae = r_metrics.MeanAbsoluteError()

            self._label_idx = 1
            self._step = self._regression_step
        
        elif self.task_type == Tasks.GENDER.value:
            num_classes = 2      
            labels = list(dataset.gender_labels.keys())                     

            # loss and evaluation metrics
            self.criterion = nn.CrossEntropyLoss()                                 
            self.train_accuracy = c_metrics.Accuracy(task=self.task_type)
            self.val_accuracy = c_metrics.Accuracy(task=self.task_type)
            self.test_accuracy = c_metrics.Accuracy(task=self.task_type)
            self.confusion_matrix = BinaryConfusionMatrixMetric(labels=labels)
           
            # test metric
            self.f1_score_micro = c_metrics.F1Score(task=self.task_type, num_classes=num_classes, average="micro")
            self.f1_score_macro = c_metrics.F1Score(task=self.task_type, num_classes=num_classes, average="macro")
            self.precision_micro = c_metrics.Precision(task=self.task_type, num_classes=num_classes, average="micro")
            self.precision_macro = c_metrics.Precision(task=self.task_type, num_classes=num_classes, average="macro")
            self.recall_micro = c_metrics.Recall(task=self.task_type, num_classes=num_classes, average="micro")
            self.recall_macro = c_metrics.Recall(task=self.task_type, num_classes=num_classes, average="macro")
            self.war = c_metrics.Recall(task=self.task_type, num_classes=num_classes, average="weighted")

            self._label_idx = 2
            self._step = self._classification_step
        
        # MLP
        params = self.loader.get_settings(["MLP"])
        params = self.loader.convert_to_obj(params=params)
        
        if self.audio_encoder and self.video_encoder:
            in_channels = self.audio_encoder.output_dim + self.video_encoder.output_dim
        elif self.audio_encoder:
            in_channels = self.audio_encoder.output_dim
        else:
            in_channels = self.video_encoder.output_dim

        params["in_channels"] = in_channels
        params["hidden_channels"] = create_hidden_channels_MLP(in_channels, num_classes, hidden_channels=params["hidden_channels"])
        self.mlp = MLP(**params)

        self.save_hyperparameters()
        # self._batch_log = BatchLog(num_classes=num_classes)
        

    @dispatch(torch.Tensor, torch.Tensor)
    def forward(self, x_video : torch.Tensor, x_audio : torch.Tensor) -> torch.Tensor:
        x_audio = self.audio_encoder(x_audio)
        x_video = self.video_encoder(x_video)
        x_concat = torch.cat((x_video, x_audio), dim=-1) # (batch, concat_features)
        logits = self.mlp(x_concat)
        return logits
    
    @dispatch(torch.Tensor, NoneType)
    def forward(self, x_video : torch.Tensor, _) -> torch.Tensor:
        x_video = self.video_encoder(x_video)   # (batch, features)
        logits = self.mlp(x_video)
        return logits
    
    @dispatch(NoneType, torch.Tensor)
    def forward(self, _, x_audio : torch.Tensor) -> torch.Tensor:
        x_audio = self.audio_encoder(x_audio) # (batch, features)
        logits = self.mlp(x_audio)
        return logits

    
    def _classification_step(self, logits, label, stage, **kwargs):
        loss = self.criterion(logits, label)
        pred = self._get_pred(logits)
        
        self.log(f"{stage}_loss", loss, prog_bar=True, **kwargs)

        if stage == "train":
            self.train_accuracy.update(pred, label)
        
        elif stage == 'val':
            self.val_accuracy.update(pred, label)
            self.confusion_matrix.update(pred, label)
        
        elif stage == 'test':
            self.test_accuracy.update(pred, label)
            self.confusion_matrix.update(pred, label)
            
            self.f1_score_micro.update(pred, label)
            self.f1_score_macro.update(pred, label)
            self.precision_micro.update(pred, label)
            self.precision_macro.update(pred, label)
            self.recall_micro.update(pred, label)
            self.recall_macro.update(pred, label)
            self.war.update(pred, label)

        return loss

    
    def _regression_step(self, logits, label, stage, **kwargs):             
        loss = self.criterion(logits, label)
        mae = self.mae(logits, label)
        self.log(f"{stage}_loss", loss, prog_bar=True, **kwargs)
        self.log(f"{stage}_mae", mae, **kwargs)
        return loss


    def training_step(self, batch, batch_idx):
        x_video, x_audio, labels = batch
        x_video = None if not self.video_encoder else x_video
        x_audio = None if not self.audio_encoder else x_audio
        logits = self(x_video, x_audio)
        label = labels[self._label_idx]
        loss = self._step(logits, label, "train", on_step=False, on_epoch=True, logger=True)
        # self._batch_log(self.current_epoch, self.global_step, "train", label)
        return loss


    def validation_step(self, batch, batch_idx):
        x_video, x_audio, labels = batch
        x_video = None if not self.video_encoder else x_video
        x_audio = None if not self.audio_encoder else x_audio
        logits = self(x_video, x_audio)
        label = labels[self._label_idx]
        loss = self._step(logits, label, "val", on_epoch=True)
        # self._batch_log(self.current_epoch, self.global_step, "val", label)
        return loss


    def test_step(self, batch, batch_idx):
        x_video, x_audio, labels = batch
        x_video = None if not self.video_encoder else x_video
        x_audio = None if not self.audio_encoder else x_audio
        logits = self(x_video, x_audio)
        label = labels[self._label_idx]
        self._step(logits, label, "test", on_epoch=True)
        # self._batch_log(self.current_epoch, self.global_step, "test", label)

    
    def configure_optimizers(self):
        data = {}

        settings = self.loader.get_settings(["optimizer"])
        settings : dict = self.loader.convert_to_obj(params=settings)
        
        optimizer = settings.pop("name")
        optimizer = optimizer(params=self.parameters(), **settings)
        data["optimizer"] = optimizer

        settings = self.loader.get_settings(["scheduler"])
        settings : dict = self.loader.convert_to_obj(params=settings)

        if settings["name"]:
            scheduler = settings.pop("name")
            scheduler = scheduler(optimizer = optimizer, **settings)
            data["lr_scheduler"] = {
                "scheduler" : scheduler,
                "monitor" : "val_loss"
            }
        
        return data

    def on_train_epoch_end(self):
        self.log("train_accuracy", self.train_accuracy.compute())
        self.train_accuracy.reset()
        return super().on_train_epoch_end()

    def on_validation_epoch_start(self) -> None:
        try:
            self.confusion_matrix.reset()
        except AttributeError:
            pass
        return super().on_validation_epoch_start()
    
    def on_validation_epoch_end(self) -> None:
        self.log("val_accuracy", self.val_accuracy.compute())
        self.val_accuracy.reset()
        try:
            self._log_confusion_matrix('val')
        except AttributeError:
            # logging.error("Confusion matrix not created")
            pass
        return super().on_validation_epoch_end() 
    
    def on_test_epoch_start(self) -> None:
        try:
            self.confusion_matrix.reset()
        except AttributeError:
            pass
        return super().on_test_epoch_start()
    
    def on_test_epoch_end(self) -> None:
        # self._batch_log.write_data(self.logger.log_dir)
        self.log("test_accuracy", self.test_accuracy.compute())
        self.log("test_f1_score_micro", self.f1_score_micro.compute())
        self.log("test_f1_score_macro", self.f1_score_macro.compute())
        self.log("test_precision_micro", self.precision_micro.compute())
        self.log("test_precision_macro", self.precision_macro.compute())
        self.log("test_recall_micro_(WA)", self.recall_micro.compute())
        self.log("test_recall_macro_(UAR)", self.recall_macro.compute())
        self.log("test_WAR", self.war.compute())

        self.test_accuracy.reset()
        self.f1_score_micro.reset()
        self.f1_score_macro.reset()
        self.precision_micro.reset()
        self.precision_macro.reset()
        self.recall_micro.reset()
        self.recall_macro.reset()
        self.war.reset()

        try:
            self._log_confusion_matrix('test')
        except AttributeError:
            pass
        return super().on_test_epoch_end()

    def _log_confusion_matrix(self, stage):
        image = self.confusion_matrix.compute()
        tb_logger = self.logger.experiment
        tb_logger.add_image(f"{stage}_confusion_matrix", image, self.global_step)

    def _get_pred(self, logits):
        if self.task_type == Tasks.EMOTION.value or self.task_type == Tasks.GENDER.value:
            prob = F.softmax(logits, dim=-1)
            pred = torch.argmax(prob, dim=1)
        
        elif self.task_type == Tasks.AGE.value:
            pass         
        
        return pred
    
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
        return f"{kind_of_model}/{self.task_type}/ST-{video_name}-{audio_name}"
    
        
    
    
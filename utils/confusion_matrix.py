from torchmetrics import ConfusionMatrix
from torchmetrics import Metric
from torchmetrics.utilities import dim_zero_cat
import torch
import numpy as np
import matplotlib.pyplot as plt

class BinaryConfusionMatrixMetric(Metric):
    
    full_state_update: bool = False
    
    def __init__(self, labels = None, **kwargs):
        super().__init__(**kwargs)
        self.add_state("preds", default=[], dist_reduce_fx="cat")
        self.add_state("target", default=[], dist_reduce_fx="cat")
        self._labels = labels
        self.matrix = ConfusionMatrix("binary", num_classes=2)

    def update(self, preds, target) -> None:
        self.preds.append(preds)
        self.target.append(target)

    def compute(self):
        # parse inputs
        preds = dim_zero_cat(self.preds)
        target = dim_zero_cat(self.target)
        self.matrix.update(preds, target)
        fig, ax = self.matrix.plot(labels=self._labels)
        fig.canvas.draw()
        buffer = fig.canvas.buffer_rgba()
        width, height = fig.canvas.get_width_height()
        image_np = np.frombuffer(buffer, dtype=np.uint8).reshape((height, width, 4))
        image_np = image_np[:, :, :3] # exclude the 4-th channel in order to have a RGB image
        image = torch.from_numpy(image_np.copy()).permute(2, 0, 1)
        self.matrix.reset()
        plt.close(fig) # to prevent memory leak
        return image


class MultiClassConfusionMatrixMetric(Metric):
    full_state_update: bool = False
    
    def __init__(self, num_classes, labels=None, **kwargs):
        super().__init__(**kwargs)
        self._labels = labels
        self.add_state("preds", default=[], dist_reduce_fx="cat")
        self.add_state("target", default=[], dist_reduce_fx="cat")
        self.matrix = ConfusionMatrix("multiclass", num_classes=num_classes)

    def update(self, preds, target) -> None:
        self.preds.append(preds)
        self.target.append(target)

    def compute(self):
        # parse inputs
        preds = dim_zero_cat(self.preds)
        target = dim_zero_cat(self.target)
        self.matrix.update(preds, target)
        fig, ax = self.matrix.plot(labels=self._labels)
        fig.canvas.draw()
        buffer = fig.canvas.buffer_rgba()
        width, height = fig.canvas.get_width_height()
        image_np = np.frombuffer(buffer, dtype=np.uint8).reshape((height, width, 4))
        image_np = image_np[:, :, :3] # exclude the 4-th channel in order to have a RGB image
        image = torch.from_numpy(image_np.copy()).permute(2, 0, 1)
        self.matrix.reset()
        plt.close(fig) # to prevent memory leak
        return image
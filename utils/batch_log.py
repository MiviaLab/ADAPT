import torch, os

class BatchLog:

    def __init__(self, num_classes : int):
        self._num_classes = num_classes
        self._data = dict()
    
    
    def __call__(self, epoch, step, stage, labels):
        count = torch.bincount(labels, minlength=self._num_classes)
        self._data[f'{stage}_epoch{epoch}_step{step}'] = str(count.tolist())
    

    def write_data(self, dir):
        # data = dict(sorted(self._data.items(), key=lambda x: int(x[0][-3:])))  verificare ordinamento (to do)
        data = self._data
        with open(os.path.join(dir, 'batchlog.txt'), "w") as f:
            for key, value in data.items():
                f.write(f"{key}: {value}\n")
 
        
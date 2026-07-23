import torch
import torch.nn as nn
from typing import Dict
from torch.optim import Optimizer

class GradNormLoss(nn.Module):

    # https://medium.com/@baicenxiao/strategies-for-balancing-multiple-loss-functions-in-deep-learning-e1a641e0bcc0

    def __init__(self, num_of_tasks : int, alpha : float, accumulate_grad_batches : int = 1, device : str = 'cuda'):
        super(GradNormLoss, self).__init__()
        self.alpha = alpha  # alpha should be small (e.g. 0.12) for symmetric tasks (similiar learning rates), bigger for more asymmetric tasks (e.g. 1.5)
        self.num_of_tasks = num_of_tasks
        self.device = device
        self.accumalate_grad_batches = accumulate_grad_batches
        
        self.weights = nn.Parameter(torch.ones(num_of_tasks, dtype=torch.float32).to(device))
        self.L_0 = None
        self.l1_loss = nn.L1Loss()
        
        self.wL_t = None
        self.L = None
    

    def forward(self, losses_t : Dict[str, torch.Tensor]):
        L_t : torch.Tensor = self._dict2tensor(losses_t)

        # initialize the losses
        if self.L_0 is None:
            self.L_0 = L_t.detach()
        
        self.wL_t = (self.weights * L_t)
        self.L = self.wL_t.sum()
        return self.L



    def compute_grad_norm(self, losses_t : Dict[str, torch.Tensor], shared_layer, net_optimizer : Optimizer, gn_optimizer : Optimizer , idx : int):
        L_t : torch.Tensor = self._dict2tensor(losses_t)
        self.weights.grad.zero_()
        
        # Calculate the gradients of the loss w.r.t. the shared parameters and their norms
        G_w_t = [torch.norm(torch.autograd.grad(self.wL_t[i], shared_layer.parameters(), retain_graph=True, create_graph=True)[0]) for i in range(self.num_of_tasks)]
        G_w_t = torch.stack(G_w_t)
        G_w_t_mean = G_w_t.mean().detach()

        # Calculate normalized losses and relative inverse training rates
        tilde_L_t = (L_t / self.L_0).detach()
        r_t = tilde_L_t / tilde_L_t.mean()

        # Calculate the gradient loss
        grad_loss = self.l1_loss(G_w_t, G_w_t_mean * (r_t ** self.alpha))

        # Compute gradients for the task weights
        self.weights.grad = torch.autograd.grad(grad_loss, self.weights, only_inputs=True)[0]

        if (idx + 1) % self.accumalate_grad_batches == 0:
            net_optimizer.step()
            gn_optimizer.step()

        self.weights.data = self.weights.data / self.weights.data.sum() * self.num_of_tasks
        
        
    def _dict2tensor(self, d : dict):
        return torch.stack([d['emotion'], d['gender']])

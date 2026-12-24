import torch
from torchrl.data import OneHot
from torchrl.modules import OneHotCategorical

action = OneHot(3).rand((4,))  # torch.bool
print(OneHotCategorical(logits=torch.randn(4, 3)).log_prob(action))

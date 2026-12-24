import torch
from tensordict import TensorDict
from tensordict.nn import TensorDictModule
from torch import nn
from torchrl.modules import NormalParamExtractor, ProbabilisticActor, TanhNormal
from torchrl.objectives import BCLoss

net = nn.Sequential(nn.Linear(4, 4), NormalParamExtractor())
actor = ProbabilisticActor(
    TensorDictModule(net, ["observation"], ["mu", "sigma"]),
    in_keys={"loc": "mu", "scale": "sigma"},
    distribution_class=TanhNormal,
)
td = TensorDict(observation=torch.randn(8, 4), action=torch.rand(8, 2) - 0.5, batch_size=[8])
print(-actor.get_dist(td.clone()).log_prob(td["action"]).mean())
print(BCLoss(actor)(td)["loss_bc"])  # different value

actor = ProbabilisticActor(
    TensorDictModule(nn.Linear(4, 3), ["observation"], ["logits"]),
    in_keys=["logits"],
    distribution_class=torch.distributions.Categorical,
)
td = TensorDict(observation=torch.randn(8, 4), action=torch.randint(3, (8,)), batch_size=[8])
print(BCLoss(actor)(td))

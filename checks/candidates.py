import inspect
import torch
from tensordict import TensorDict
from tensordict.nn import TensorDictModule
from torch import nn
from torchrl.data import OneHot
from torchrl.modules import MaskedOneHotCategorical, OneHotCategorical, ProbabilisticActor, ValueOperator
from torchrl.objectives import ACTLoss, ClipPPOLoss, ReinforceLoss

torch.manual_seed(0)


def attempt(name, fn):
    try:
        print("OK ", name, fn())
    except Exception as err:
        print("EXC", name, type(err).__name__, str(err)[:120].replace("\n", " "))


logits, spec = torch.randn(4, 3), OneHot(3)
action = spec.rand((4,))
print("OK  spec action dtype", action.dtype)
d = OneHotCategorical(logits=logits)
m = MaskedOneHotCategorical(logits=logits, mask=torch.ones(4, 3, dtype=torch.bool))
print("OK  sample dtypes", d.sample().dtype, m.sample().dtype)
for name, dist in (("one-hot", d), ("masked one-hot", m)):
    attempt(name + " long", lambda: dist.log_prob(action.long()).shape)
    attempt(name + " bool", lambda: dist.log_prob(action).shape)

net = TensorDictModule(nn.Linear(4, 3), ["observation"], ["logits"])
actor = ProbabilisticActor(net, in_keys=["logits"], spec=spec, distribution_class=OneHotCategorical, return_log_prob=True)
value = ValueOperator(nn.Linear(4, 1), in_keys=["observation"])
td = TensorDict(observation=torch.randn(4, 4), batch_size=[4])
print("OK  actor action dtype", actor(td.clone())["action"].dtype)
td.update(dict(action=action, action_log_prob=torch.zeros(4), advantage=torch.ones(4, 1), value_target=torch.ones(4, 1)))
attempt("ClipPPO spec action", lambda: ClipPPOLoss(actor, value)(td.clone())["loss_objective"].item())
attempt("Reinforce spec action", lambda: ReinforceLoss(actor, value)(td.clone())["loss_actor"].item())


class Act(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(4, 6)

    def forward(self, obs, chunk):
        return self.lin(obs).unflatten(-1, (3, 2)), obs[..., :2], obs[..., 2:]


net = TensorDictModule(Act(), ["observation", "action_chunk"], ["action_pred", "mu", "log_var"])
loss = ACTLoss(net)
key = loss.tensor_keys.action_chunk
base = TensorDict(observation=torch.randn(4, 4), batch_size=[4]).set(key, torch.randn(4, 3, 2))
pad = torch.zeros(4, 3, dtype=torch.bool)
pad[:, -1] = True
base["action_is_pad"] = pad
other = base.clone()
other.get(key)[:, -1] = 100.0
attempt("ACT key", lambda: key)
attempt("ACT loss, padded steps 0 vs 100", lambda: [loss(x)["loss_reconstruction"].item() for x in (base, other)])
print("OK  ACT accepted keys", list(inspect.signature(ACTLoss._AcceptedKeys).parameters))

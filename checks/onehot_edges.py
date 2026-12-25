import torch
from tensordict import TensorDict
from tensordict.nn import CompositeDistribution, TensorDictModule
from torch import nn
from torchrl.data import OneHot
from torchrl.modules import (Actor, MaskedOneHotCategorical, NormalParamExtractor, OneHotCategorical,
    OneHotOrdinal, ProbabilisticActor, TanhNormal, ValueOperator)
from torchrl.objectives import A2CLoss, BCLoss, ClipPPOLoss, ReinforceLoss
from torchrl.objectives.value import GAE
from torchrl.testing.mocking_classes import DiscreteActionVecMockEnv


def attempt(name, fn):
    try:
        print("OK ", name, fn())
    except Exception as err:
        print("EXC", name, type(err).__name__, str(err)[:150].replace("\n", " "))


torch.manual_seed(0)
print("#### one-hot")
for shape in ((), (4,), (2, 5)):
    logits, act = torch.randn(*shape, 3), OneHot(3).rand(shape)
    for cls in (OneHotCategorical, OneHotOrdinal):
        attempt(f"{cls.__name__} {shape}", lambda: torch.equal(cls(logits).log_prob(act), cls(logits).log_prob(act.long())))
d = OneHotCategorical(logits=torch.randn(4, 3))
act = OneHot(3).rand((7, 4))
attempt("extra sample dim", lambda: d.log_prob(act).shape)
act = OneHot(3).rand((4,))
for dt in (torch.bool, torch.uint8, torch.int32, torch.int64, torch.float32, torch.float64):
    attempt(f"dtype {dt}", lambda: torch.allclose(d.log_prob(act.to(dt)), d.log_prob(act.long())))
lg = torch.randn(4, 3)
attempt("compile fullgraph bool", lambda: torch.allclose(torch.compile(lambda l, a: OneHotCategorical(logits=l).log_prob(a), fullgraph=True, backend="eager")(lg, act), OneHotCategorical(logits=lg).log_prob(act.long())))
attempt("vmap bool", lambda: torch.vmap(lambda l, a: OneHotCategorical(logits=l).log_prob(a))(lg, act).shape)
def grad():
    l = lg.clone().requires_grad_(); OneHotCategorical(logits=l).log_prob(act).sum().backward(); return l.grad.isfinite().all().item() and l.grad.norm().item() > 0
attempt("gradient", grad)

print("#### one-hot, random rollout from an env into the losses")
env = DiscreteActionVecMockEnv(categorical_action_encoding=False)
data = env.rollout(6)
print("OK  rollout action dtype", data["action"].dtype, tuple(data["action"].shape))
n_obs, n_act = data["observation"].shape[-1], data["action"].shape[-1]
actor = ProbabilisticActor(TensorDictModule(nn.Linear(n_obs, n_act), ["observation"], ["logits"]),
    in_keys=["logits"], spec=env.action_spec, distribution_class=OneHotCategorical, return_log_prob=True)
value = ValueOperator(nn.Linear(n_obs, 1), in_keys=["observation"])
data = data.apply(lambda x: x.float() if x.dtype == torch.float64 else x)
def rl(cls):
    td = GAE(gamma=0.99, lmbda=0.95, value_network=value)(data.clone())
    if "action_log_prob" not in td.keys():
        td["action_log_prob"] = torch.zeros(td.shape)
    loss = cls(actor, value)(td); sum(v for k, v in loss.items() if k.startswith("loss_")).backward()
    return [round(v.item(), 3) for k, v in sorted(loss.items()) if k.startswith("loss_")]
for cls in (ClipPPOLoss, A2CLoss, ReinforceLoss):
    attempt(cls.__name__, lambda: rl(cls))
attempt("BCLoss one-hot", lambda: BCLoss(actor)(data.clone())["loss_bc"].item())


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

print("#### bc")
def params(td, *keys): return td
net = TensorDictModule(nn.Linear(4, 4), ["observation"], [("params", "x")])
split = TensorDictModule(lambda x: (x[..., :2], x[..., 2:].exp()), [("params", "x")], [("params", "action", "loc"), ("params", "action", "scale")])
from tensordict.nn import TensorDictSequential
comp = ProbabilisticActor(TensorDictSequential(net, split), in_keys=["params"], distribution_class=CompositeDistribution,
    distribution_kwargs=dict(distribution_map=dict(action=TanhNormal)))
cont = TensorDict(observation=torch.randn(8, 4), action=torch.rand(8, 2) - 0.5, batch_size=[8])
attempt("composite actor", lambda: BCLoss(comp)(cont.clone())["loss_bc"].item())
agents = nn.Sequential(nn.Linear(4, 4), NormalParamExtractor())
ma = ProbabilisticActor(TensorDictModule(agents, [("agents", "observation")], [("agents", "loc"), ("agents", "scale")]),
    in_keys={"loc": ("agents", "loc"), "scale": ("agents", "scale")}, out_keys=[("agents", "action")], distribution_class=TanhNormal)
mtd = TensorDict(agents=TensorDict(observation=torch.randn(8, 3, 4), action=torch.rand(8, 3, 2) - 0.5, batch_size=[8, 3]), batch_size=[8])
def multi():
    loss = BCLoss(ma); loss.set_keys(action=("agents", "action")); want = -ma.get_dist(mtd.clone()).log_prob(mtd["agents", "action"]).mean()
    return round(loss(mtd.clone())["loss_bc"].item(), 4), round(want.item(), 4)
attempt("multi-agent (loss, nll)", multi)
normal = ProbabilisticActor(TensorDictModule(agents, ["observation"], ["loc", "scale"]), in_keys=["loc", "scale"], distribution_class=TanhNormal)
for fn in ("l1", "l2", "smooth_l1", None):
    attempt(f"stochastic actor loss_function={fn}", lambda: BCLoss(normal, loss_function=fn)(cont.clone())["loss_bc"].isfinite().item())
for red in ("none", "sum"):
    attempt(f"nll reduction={red}", lambda: tuple(BCLoss(normal, reduction=red)(cont.clone())["loss_bc"].shape))
logits = Actor(nn.Linear(4, 3), in_keys=["observation"], out_keys=["action"])
one = TensorDict(observation=torch.randn(4), action=torch.tensor(1), batch_size=[])
attempt("cross-entropy without batch", lambda: BCLoss(logits)(one)["loss_bc"].shape)
probs = TensorDict(observation=torch.randn(8, 4), action=torch.rand(8, 3).softmax(-1), batch_size=[8])
attempt("cross-entropy class probabilities", lambda: torch.isclose(BCLoss(logits, loss_function="cross_entropy")(probs.clone())["loss_bc"], nn.functional.cross_entropy(logits.module(probs["observation"]), probs["action"])).item())
padded = TensorDict(observation=torch.randn(4, 5, 4), action=torch.randint(3, (4, 5)), pad=torch.zeros(4, 5, dtype=torch.bool), batch_size=[4, 5])
def pad():
    loss = BCLoss(logits); loss.set_keys(pad_mask="pad"); return loss(padded.clone())["loss_bc"].isfinite().item()
attempt("cross-entropy with pad mask and time", pad)
def fit(actor, td, steps=300):
    loss = BCLoss(actor); opt = torch.optim.Adam(loss.parameters(), 3e-2); first = None
    for _ in range(steps):
        l = loss(td.clone())["loss_bc"]; opt.zero_grad(); l.backward(); opt.step(); first = first if first is not None else l.item()
    return round(first, 3), round(l.item(), 3)
cat = ProbabilisticActor(TensorDictModule(nn.Linear(4, 3), ["observation"], ["logits"]), in_keys=["logits"], distribution_class=torch.distributions.Categorical)
obs = torch.randn(256, 4); expert = TensorDict(observation=obs, action=(obs @ torch.randn(4, 3)).argmax(-1), batch_size=[256])
def clone_policy():
    r = fit(cat, expert); acc = (cat.get_dist(expert.clone()).logits.argmax(-1) == expert["action"]).float().mean().item(); return r, "accuracy", round(acc, 3)
attempt("cloning a categorical expert (first, last loss)", clone_policy)

from torchrl.modules import Delta, TanhDelta
for cls in (Delta, TanhDelta):
    det = ProbabilisticActor(TensorDictModule(nn.Linear(4, 2), ["observation"], ["param"]), in_keys=["param"], distribution_class=cls)
    attempt(f"{cls.__name__} actor (loss, mse)", lambda: (round(BCLoss(det)(cont.clone())["loss_bc"].item(), 4), round(nn.functional.mse_loss(det(cont.clone())["action"], cont["action"]).item(), 4)))
    attempt(f"{cls.__name__} fit (first, last loss)", lambda: fit(det, cont))
for k in (normal, cat, comp):
    attempt("eval mode grads finite", lambda: (BCLoss(k)((expert if k is cat else cont).clone())["loss_bc"].backward(), all(p.grad is None or p.grad.isfinite().all().item() for p in k.parameters()))[1])

import torch
from tensordict import TensorDict
from tensordict.nn import TensorDictModule
from torch import nn
from torchrl.modules import NormalParamExtractor, OneHotCategorical, ProbabilisticActor, TanhNormal
from torchrl.objectives import BCLoss


def categorical(dist, key="logits"):
    net = TensorDictModule(nn.Linear(4, 3), ["observation"], [key])
    return ProbabilisticActor(net, in_keys={"logits": key}, distribution_class=dist)


def normal(loc, scale):
    net = nn.Sequential(nn.Linear(4, 4), NormalParamExtractor())
    net = TensorDictModule(net, ["observation"], [loc, scale])
    return ProbabilisticActor(
        net, in_keys={"loc": loc, "scale": scale}, distribution_class=TanhNormal
    )


def check(name, actor, action, batch, **kwargs):
    td = TensorDict(observation=torch.randn(*batch, 4), action=action, batch_size=batch)
    try:
        expected = -actor.get_dist(td.clone()).log_prob(action).mean()
        losses = [BCLoss(actor, **kwargs)(td.clone())["loss_bc"].item() for _ in range(2)]
        ok = all(abs(x - expected.item()) < 1e-5 for x in losses)
        print("OK " if ok else "BAD", name, "nll", round(expected.item(), 4), "loss", losses)
    except Exception as err:
        print("EXC", name, type(err).__name__, str(err)[:140].replace("\n", " "))


torch.manual_seed(0)
C = torch.distributions.Categorical
cont = torch.rand(8, 2) - 0.5
check("normal loc/scale", normal("loc", "scale"), cont, [8])
check("normal nested keys", normal(("agents", "loc"), ("agents", "scale")), cont, [8])
check("normal renamed keys", normal("mu", "sigma"), cont, [8])
check("categorical", categorical(C), torch.randint(3, (8,)), [8])
check("categorical time dim", categorical(C), torch.randint(3, (8, 5)), [8, 5])
onehot = nn.functional.one_hot(torch.randint(3, (8,)), 3)
check("one-hot bool", categorical(OneHotCategorical), onehot.bool(), [8])
check("one-hot long", categorical(OneHotCategorical), onehot, [8])
check("one-hot renamed", categorical(OneHotCategorical, "my_logits"), onehot.bool(), [8])

for t in (5, 3):
    net = TensorDictModule(nn.Linear(4, 3), ["observation"], ["action"])
    obs, act = torch.randn(8, t, 4), torch.randint(3, (8, t))
    td = TensorDict(observation=obs, action=act, batch_size=[8, t])
    want = nn.functional.cross_entropy(net.module(obs).flatten(0, 1), act.flatten())
    for fn in ("cross_entropy", None):
        try:
            got = BCLoss(net, loss_function=fn)(td.clone())["loss_bc"]
            print("OK " if torch.isclose(got, want) else "BAD", "logits T", t, fn, want.item(), got.item())
        except Exception as err:
            print("EXC logits T", t, fn, type(err).__name__, str(err)[:140])

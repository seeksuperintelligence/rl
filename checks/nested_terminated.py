import torch
from tensordict import TensorDict
from torchrl.data import LazyTensorStorage, ReplayBuffer
from torchrl.envs.transforms import MultiStepTransform

T = 6
terminated = torch.zeros(T, 1, dtype=torch.bool)
terminated[3] = True
group = terminated.unsqueeze(-2).expand(T, 2, 1)
data = TensorDict(
    observation=torch.arange(T).float().unsqueeze(-1),
    next=TensorDict(
        observation=torch.arange(1, T + 1).float().unsqueeze(-1),
        reward=torch.ones(T, 1),
        done=terminated.clone(),
        terminated=terminated.clone(),
        agents=TensorDict(done=group.clone(), terminated=group.clone(), batch_size=[T, 2]),
        batch_size=[T],
    ),
    batch_size=[T],
)
for done_keys in (None, ["done", "terminated", ("agents", "done"), ("agents", "terminated")]):
    rb = ReplayBuffer(
        storage=LazyTensorStorage(10),
        transform=MultiStepTransform(n_steps=3, gamma=0.9, done_keys=done_keys),
    )
    rb.extend(data.clone())
    rb.extend(data.clone())
    out = rb[:]["next"][:6]
    print("done_keys", done_keys)
    print(" next obs         ", out["observation"].squeeze(-1).tolist())
    print(" terminated       ", out["terminated"].squeeze(-1).int().tolist())
    print(" agents terminated", out["agents", "terminated"][:, 0, 0].int().tolist())
    print(" agents done      ", out["agents", "done"][:, 0, 0].int().tolist())

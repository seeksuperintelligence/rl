import torch
from torchrl.collectors import Collector
from torchrl.data import LazyTensorStorage, SliceSampler, TensorDictReplayBuffer
from torchrl.envs import PendulumEnv, SerialEnv, StepCounter, TransformedEnv
from torchrl.modules import RandomPolicy
from torchrl.trainers import ReplayBufferTrainer


def make():
    return TransformedEnv(PendulumEnv(), StepCounter(max_steps=5))


for name, env, frames in (("single", make(), 12), ("serial", SerialEnv(2, make), 24)):
    collector = Collector(env, RandomPolicy(env.action_spec), frames_per_batch=frames, total_frames=frames)
    batch = next(iter(collector)).clone()
    collector.shutdown()
    print(name, tuple(batch.shape), tuple(batch["next", "truncated"].shape))
    print(" collected done     ", batch["next", "done"].squeeze(-1).int().tolist())
    print(" collected truncated", batch["next", "truncated"].squeeze(-1).int().tolist())
    rb = TensorDictReplayBuffer(storage=LazyTensorStorage(100), batch_size=4)
    ReplayBufferTrainer(rb, flatten_tensordicts=True).extend(batch.clone())
    print(" stored done        ", rb[:]["next", "done"].squeeze(-1).int().tolist())
    print(" stored truncated   ", rb[:]["next", "truncated"].squeeze(-1).int().tolist())
    rb = TensorDictReplayBuffer(
        storage=LazyTensorStorage(100),
        sampler=SliceSampler(slice_len=2, end_key=("next", "truncated"), strict_length=True),
        batch_size=4,
    )
    ReplayBufferTrainer(rb, flatten_tensordicts=True).extend(batch.clone())
    try:
        print(" slices", rb.sample()["step_count"].squeeze(-1).tolist())
    except Exception as err:
        print(" slices FAILED", type(err).__name__, str(err)[:150])

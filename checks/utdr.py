import os

os.environ["RL_WARNINGS"] = "0"
from types import SimpleNamespace

from torchrl.trainers.trainers import UTDRHook

rb = SimpleNamespace(write_count=100, batch_size=None)
trainer = SimpleNamespace(replay_buffer=rb, _optim_count=10)
try:
    print(UTDRHook(trainer)())
except Exception as err:
    print("FAILED", type(err).__name__, err)

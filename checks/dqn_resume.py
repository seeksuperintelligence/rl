import tempfile
import warnings

warnings.simplefilter("ignore")
import torch
from tensordict.nn import TensorDictModule, TensorDictSequential
from torch import nn, optim
from torchrl.checkpoint import Checkpoint
from torchrl.collectors import Collector
from torchrl.data import LazyTensorStorage, TensorDictReplayBuffer
from torchrl.envs import GymEnv
from torchrl.modules import EGreedyModule, QValueActor
from torchrl.objectives import DQNLoss, SoftUpdate
from torchrl.trainers.algorithms.dqn import DQNTrainer


def make(total_frames, path):
    env = GymEnv("CartPole-v1", categorical_action_encoding=False)
    net = nn.Linear(env.observation_spec["observation"].shape[-1], 2)
    actor = QValueActor(net, in_keys=["observation"], spec=env.action_spec)
    greedy = EGreedyModule(env.action_spec, eps_init=1.0, eps_end=0.1, annealing_num_steps=1000)
    loss = DQNLoss(actor, action_space=env.action_spec, delay_value=True)
    loss.make_value_estimator(gamma=0.99)
    return DQNTrainer(
        collector=Collector(env, TensorDictSequential(actor, greedy), frames_per_batch=20, total_frames=total_frames),
        total_frames=total_frames,
        frame_skip=1,
        optim_steps_per_batch=1,
        loss_module=loss,
        optimizer=optim.Adam(loss.parameters()),
        replay_buffer=TensorDictReplayBuffer(storage=LazyTensorStorage(2000), batch_size=8),
        target_net_updater=SoftUpdate(loss, tau=0.01),
        greedy_module=greedy,
        checkpoint=Checkpoint(),
        save_trainer_file=path,
        progress_bar=False,
        enable_logging=False,
    )


path = tempfile.mkdtemp() + "/ckpt"
first = make(200, path)
first.train()
print("after 200 frames   eps", round(first.greedy_module.eps.item(), 4), "frames", first.collected_frames)
second = make(400, path)
second.load_from_file(path)
print("restored           eps", round(second.greedy_module.eps.item(), 4), "frames", second.collected_frames)
second.train()
print("resumed to", second.collected_frames, "eps", round(second.greedy_module.eps.item(), 4))
full = make(second.collected_frames, tempfile.mkdtemp() + "/ckpt")
full.train()
print("without a restart  eps", round(full.greedy_module.eps.item(), 4), "frames", full.collected_frames)

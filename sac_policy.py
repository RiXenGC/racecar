import numpy as np
import torch
import torch.nn.functional as F
from metadrive.envs.marl_envs import MultiAgentBottleneckEnv
from metadrive.policy.idm_policy import IDMPolicy
from ray.rllib.core.models.base import ENCODER_OUT


def _action_index(value):
    return int(np.clip(int(np.rint(value + 1.0)), 0, 2))


def collect_idm_demonstrations(env_config, num_episodes=3, seed=5):
    config = dict(env_config)
    config["agent_policy"] = IDMPolicy
    config["discrete_action"] = True
    env = MultiAgentBottleneckEnv(config)
    observations, actions = [], []
    try:
        for episode_index in range(num_episodes):
            current_observations, _ = env.reset(seed=seed + episode_index)
            for _ in range(env.config["horizon"]):
                active_ids = set(current_observations).intersection(env.agents)
                expert_actions = {}
                for agent_id in active_ids:
                    vehicle = env.agents[agent_id]
                    steering, throttle = env.engine.get_policy(vehicle.id).act(agent_id)
                    action = _action_index(throttle) * 3 + _action_index(steering)
                    expert_actions[agent_id] = action
                    observations.append(current_observations[agent_id])
                    actions.append(action)

                current_observations, _, terminated, truncated, _ = env.step(expert_actions)
                if terminated["__all__"] or truncated["__all__"]:
                    break
    finally:
        env.close()
    return np.asarray(observations, dtype=np.float32), np.asarray(actions, dtype=np.int64)


def _train_actor(learner, observations, targets, epochs, batch_size):
    module = learner.module["shared_policy"]
    parameters = list(module.pi_encoder.parameters()) + list(module.pi.parameters())
    optimizer = torch.optim.Adam(parameters, lr=1e-3)
    device = next(module.parameters()).device
    class_weights = torch.ones(9, device=device)
    class_weights[3:6] = 0.5
    class_weights[6:] = 2.0
    random = np.random.default_rng(5)
    epoch_losses = []
    for _ in range(epochs):
        indices = random.permutation(len(observations))
        losses = []
        for start in range(0, len(indices), batch_size):
            batch_indices = indices[start:start + batch_size]
            obs = torch.as_tensor(observations[batch_indices], dtype=torch.float32, device=device)
            target = torch.as_tensor(targets[batch_indices], dtype=torch.int64, device=device)
            logits = module.pi(module.pi_encoder({"obs": obs})[ENCODER_OUT])
            loss = F.cross_entropy(logits, target, weight=class_weights)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        epoch_losses.append(float(np.mean(losses)))
    return epoch_losses


def _cpu_state(value):
    if torch.is_tensor(value):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: _cpu_state(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_cpu_state(item) for item in value)
    return value


def pretrain_sac_actor(algorithm, observations, targets, epochs=5):
    results = algorithm.learner_group.foreach_learner(
        lambda learner: _train_actor(learner, observations, targets, epochs, 256)
    )
    losses = [result.get() for result in results.ignore_errors()]
    if not losses:
        raise RuntimeError("SAC actor pretraining failed")
    state_results = algorithm.learner_group.foreach_learner(
        lambda learner: learner.module["shared_policy"].get_state()
    )
    states = [result.get() for result in state_results.ignore_errors()]
    if not states:
        raise RuntimeError("Could not read the pretrained SAC actor")
    algorithm.get_module("shared_policy").set_state(_cpu_state(states[0]))
    return losses[0]

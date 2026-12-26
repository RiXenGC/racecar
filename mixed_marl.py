import gymnasium as gym
import numpy as np
from metadrive.envs.marl_envs import MultiAgentBottleneckEnv
from metadrive.policy.env_input_policy import EnvInputPolicy
from metadrive.policy.idm_policy import IDMPolicy
from ray.rllib.env.multi_agent_env import MultiAgentEnv

from bottleneck_utils import bottleneck_config

RL_AGENT_IDS = tuple(f"agent{i}" for i in range(5))
IDM_AGENT_IDS = frozenset(f"agent{i}" for i in range(5, 10))


class MixedAgentPolicy(EnvInputPolicy):
    def __init__(self, control_object, random_seed=None, config=None):
        super().__init__(control_object, random_seed)
        self._idm_policy = (
            IDMPolicy(control_object, random_seed)
            if control_object.id in IDM_AGENT_IDS
            else None
        )

    def act(self, agent_id):
        if self._idm_policy is not None:
            return self._idm_policy.act(agent_id)
        return super().act(agent_id)

    def destroy(self):
        if self._idm_policy is not None:
            self._idm_policy.destroy()
        super().destroy()


def mixed_bottleneck_config(discrete_action=False, **overrides):
    config = bottleneck_config(
        num_agents=10,
        traffic_density=0.0,
        discrete_action=discrete_action,
    )
    config.update(overrides)
    config["agent_policy"] = MixedAgentPolicy
    config["force_reuse_object_name"] = True
    return config


class RLlibMixedBottleneckEnv(MultiAgentEnv):
    def __init__(self, config=None):
        super().__init__()
        self.env = MultiAgentBottleneckEnv(config)
        self.possible_agents = list(RL_AGENT_IDS)
        self.agents = list(RL_AGENT_IDS)
        self._agent_ids = set(RL_AGENT_IDS)
        self.observation_spaces = {
            agent_id: self.env.observation_spaces[agent_id]
            for agent_id in RL_AGENT_IDS
        }
        self.action_spaces = {
            agent_id: self.env.action_spaces[agent_id]
            for agent_id in RL_AGENT_IDS
        }
        self.observation_space = gym.spaces.Dict(self.observation_spaces)
        self.action_space = gym.spaces.Dict(self.action_spaces)
        self.last_raw_infos = {}

    @property
    def num_agents(self):
        return len(self.agents)

    def _filter(self, values):
        return {agent_id: values[agent_id] for agent_id in RL_AGENT_IDS if agent_id in values}

    def reset(self, *, seed=None, options=None):
        observations, infos = self.env.reset(seed=seed, options=options)
        self.agents = [agent_id for agent_id in RL_AGENT_IDS if agent_id in observations]
        self.last_raw_infos.clear()
        self.last_raw_infos.update(infos)
        return self._filter(observations), self._filter(infos)

    def step(self, action_dict):
        full_actions = {
            agent_id: action_dict.get(agent_id, np.zeros(2, dtype=np.float32))
            for agent_id in self.env.agents
        }
        observations, rewards, terminated, truncated, infos = self.env.step(full_actions)
        self.agents = [agent_id for agent_id in RL_AGENT_IDS if agent_id in observations]
        self.last_raw_infos.update(infos)

        terminated = self._filter(terminated)
        terminated["__all__"] = all(terminated.get(agent_id, True) for agent_id in RL_AGENT_IDS)
        truncated = self._filter(truncated)
        truncated["__all__"] = all(truncated.get(agent_id, True) for agent_id in RL_AGENT_IDS)
        return (
            self._filter(observations),
            self._filter(rewards),
            terminated,
            truncated,
            self._filter(infos),
        )

    def render(self, *args, **kwargs):
        return self.env.render(*args, **kwargs)

    def close(self):
        self.env.close()

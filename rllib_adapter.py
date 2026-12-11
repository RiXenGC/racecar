import numpy as np
import torch
from metadrive.envs.marl_envs import MultiAgentBottleneckEnv, MultiAgentRoundaboutEnv
from ray.rllib.env.multi_agent_env import MultiAgentEnv


def deterministic_actions(algorithm, observations, policy_id="shared_policy"):
    module = algorithm.get_module(policy_id)
    agent_ids = list(observations)
    batch = torch.from_numpy(np.stack([observations[agent_id] for agent_id in agent_ids]))
    output = module.forward_inference({"obs": batch})
    distribution = module.get_inference_action_dist_cls().from_logits(output["action_dist_inputs"])
    actions = distribution.to_deterministic().sample().cpu().numpy()
    return dict(zip(agent_ids, actions))


class RLlibRoundaboutEnv(MultiAgentRoundaboutEnv, MultiAgentEnv):
    def __init__(self, config=None):
        config = dict(config or {})
        config.setdefault("allow_respawn", False)
        config.setdefault("num_scenarios", 100)
        MultiAgentRoundaboutEnv.__init__(self, config)
        self._agent_ids = set(self.possible_agents)

    @property
    def num_agents(self):
        return self._num_agents

    @num_agents.setter
    def num_agents(self, value):
        self._num_agents = value


class RLlibBottleneckEnv(MultiAgentBottleneckEnv, MultiAgentEnv):
    def __init__(self, config=None):
        config = dict(config or {})
        config.setdefault("allow_respawn", False)
        config.setdefault("num_scenarios", 100)
        MultiAgentBottleneckEnv.__init__(self, config)
        self._agent_ids = set(self.possible_agents)

    @property
    def num_agents(self):
        return self._num_agents

    @num_agents.setter
    def num_agents(self, value):
        self._num_agents = value

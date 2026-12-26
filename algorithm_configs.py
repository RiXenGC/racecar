from ray.rllib.algorithms.dqn.dqn import DQNConfig
from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.algorithms.sac.sac import SACConfig


def build_algorithm_config(name, env_config, train_batch_size=256, seed=5, num_gpus=0):
    
    if name == "PPO":
        config = (
            PPOConfig()
            .environment("BottleneckRLlib", env_config=env_config)
            .framework("torch")
            .env_runners(num_env_runners=0)
            .multi_agent(
                policies={"shared_policy"},
                policy_mapping_fn=lambda agent_id, *args, **kwargs: "shared_policy",
            )
            .training(
                train_batch_size=train_batch_size,
                minibatch_size=64,
                num_epochs=2,
                clip_param=0.2,
                vf_loss_coeff=0.5,
                entropy_coeff=0.001,
            )
        )
        
    elif name == "DQN":
        config = (
            DQNConfig()
            .environment("BottleneckRLlib", env_config=env_config)
            .framework("torch")
            .env_runners(num_env_runners=0)
            .multi_agent(
                policies={"shared_policy"},
                policy_mapping_fn=lambda agent_id, *args, **kwargs: "shared_policy",
            )
            
            .training(
                train_batch_size=train_batch_size,
                num_steps_sampled_before_learning_starts=500,
                target_network_update_freq=1000,
                num_atoms=1,
                n_step=1,
                lr=3e-4,
                hiddens=[64, 64],
                td_error_loss_fn="huber",
                replay_buffer_config={
                    "type": "MultiAgentEpisodeReplayBuffer",
                    "capacity": 50000,
                },
            )
        )
        
    elif name == "SAC":
        env_config = dict(env_config)
        env_config["discrete_action"] = True
        config = (
            SACConfig()
            .environment("BottleneckRLlib", env_config=env_config)
            .framework("torch")
            .env_runners(num_env_runners=0)
            .multi_agent(
                policies={"shared_policy"},
                policy_mapping_fn=lambda agent_id, *args, **kwargs: "shared_policy",
            )
            .training(
                train_batch_size_per_learner=train_batch_size,
                num_steps_sampled_before_learning_starts=500,
                tau=0.005,
                target_entropy=0.5,
                initial_alpha=0.05,
                alpha_lr=1e-4,
                actor_lr=1e-5,
                critic_lr=3e-4,
                replay_buffer_config={
                    "type": "MultiAgentEpisodeReplayBuffer",
                    "capacity": 50000,
                },
            )
        )
        
    else:
        raise ValueError(f"Unsupported algorithm: {name}")

    config.seed = seed
    config.num_gpus = num_gpus
    config.num_gpus_per_learner = num_gpus
    return config

import copy


def bottleneck_config(
    num_agents=10,
    traffic_density=0.05,
    agent_policy=None,
    use_render=False,
    discrete_action=False,
    bottle_lane_num=4,
    neck_lane_num=1,
    neck_length=20,
    exit_length=60,
    spawn_roads=None,
    use_lateral_reward=True,
    driving_reward=1.0,
    speed_reward=0.5,
    success_reward=50.0,
):
    config = {
        "num_agents": num_agents,
        "start_seed": 5,
        "num_scenarios": 100,
        "traffic_density": traffic_density,
        "allow_respawn": False,
        "delay_done": 25,
        "horizon": 300,
        "crash_done": True,
        "out_of_road_done": True,
        "cross_yellow_line_done": True,
        "use_lateral_reward": use_lateral_reward,
        "driving_reward": driving_reward,
        "speed_reward": speed_reward,
        "success_reward": success_reward,
        "truncate_as_terminate": True,
        "decision_repeat": 5,
        "physics_world_step_size": 0.02,
        "discrete_action": discrete_action,
        "use_multi_discrete": False,
        "discrete_steering_dim": 3,
        "discrete_throttle_dim": 3,
        "use_render": use_render,
        "log_level": 50,
        "map_config": {
            "exit_length": exit_length,
            "bottle_lane_num": bottle_lane_num,
            "neck_lane_num": neck_lane_num,
            "neck_length": neck_length,
        },
        "vehicle_config": {
            "vehicle_model": "static_default",
            "lidar": {"num_lasers": 72, "distance": 40, "num_others": 0},
            "side_detector": {"num_lasers": 4, "distance": 50},
            "lane_line_detector": {"num_lasers": 4, "distance": 20},
        },
    }
    if agent_policy is not None:
        config["agent_policy"] = agent_policy
    if spawn_roads is not None:
        config["spawn_roads"] = spawn_roads
    return config


def with_main_camera(config):
    config = copy.deepcopy(config)
    config.update({
        "image_observation": True,
        "window_size": (640, 400),
        "interface_panel": [],
        "sensors": {"main_camera": ()},
    })
    config["vehicle_config"]["image_source"] = "main_camera"
    return config


def route_completion(env, agent_id):
    vehicle = env.agent_manager.get_agent(agent_id, raise_error=False)
    if vehicle is None:
        return 0.0
    return float(vehicle.navigation.route_completion)


def route_from_info(env, agent_id, info):
    if info.get("arrive_dest", False):
        return 1.0
    return route_completion(env, agent_id)

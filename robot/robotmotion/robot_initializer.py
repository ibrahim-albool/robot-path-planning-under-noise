import numpy as np
import os


class RobotInitializer:
    def __init__(self, robot_env, dynamics_randomization=False):
        self.env = robot_env
        self.initialize(dynamics_randomization)

    def initialize(self, dynamics_randomization):
        env = self.env

        state_est_size = 9
        env.observation_space = np.zeros(state_est_size)
        env.action_space = np.zeros(2)

        #
        env.simulator_max_x = 7.
        env.simulator_max_y = 7.

        env.starting_location_sampling_min_radius = 0.5
        env.starting_location_sampling_max_radius = 1.5
        env.starting_location_polar_angle_range = 2 * np.pi
        env.starting_location_robot_yaw_range = 2 * np.pi

        # plant states
        # distance between wheels
        env.d = 0.1
        # sampling time
        env.sampling_time = 1e-2
        # simulation time
        env.termination_time = 30.0
        env.number_of_steps = int(env.termination_time / env.sampling_time)
        env.number_of_agents = 1

        env.final_desired_x = 0.
        env.final_desired_y = 0.

        env.x, env.y, env.theta = self.sample_starting_location()

        env.x_o = env.x
        env.y_o = env.y
        env.theta_o = env.theta

        env.x_dot, env.y_dot, env.theta_dot = 0., 0., 0.
        env.x_dot_o, env.y_dot_o, env.theta_dot_o = env.x_dot, env.y_dot, env.theta_dot

        env.init_distance_sq = (env.final_desired_x - env.x) ** 2 + (env.final_desired_y - env.y) ** 2
        env.distance_from_destination = env.init_distance_sq
        env.destination_thresh_radius = 0.05

        env.x_e = 0
        env.y_e = 0

        env.u_l = 0
        env.u_r = 0

        env.obs_means = [0, 0, 0]
        # env.obs_var = [0.03, 0.03, 0.09]
        env.obs_var = [0.001, 0.001, 0.003]
        env.inp_means = [0, 0]
        env.inp_vars = [0.001, 0.001]
        # env.inp_vars = [0.03, 0.03]

        env.include_input_disturbance = False
        env.include_output_disturbance = False

        # history
        env.x_hist = [[env.x, env.y, env.theta, env.x_dot, env.y_dot, env.theta_dot]]
        env.x_obs_hist = []

        env.counter = 0

    def reset(self):
        env = self.env

        env.x, env.y, env.theta = self.sample_starting_location()

        env.x_o = env.x
        env.y_o = env.y
        env.theta_o = env.theta

        env.x_dot, env.y_dot, env.theta_dot = 0., 0., 0.
        env.x_dot_o, env.y_dot_o, env.theta_dot_o = env.x_dot, env.y_dot, env.theta_dot

        env.init_distance_sq = (env.final_desired_x - env.x) ** 2 + (env.final_desired_y - env.y) ** 2
        env.distance_from_destination = env.init_distance_sq

        env.x_e = 0
        env.y_e = 0

        env.u_l = 0
        env.u_r = 0

        # history
        env.x_hist = [[env.x, env.y, env.theta, env.x_dot, env.y_dot, env.theta_dot]]
        env.x_obs_hist = []

        env.reward_hist = []
        env.return_hist = []
        env.distance_from_destination_hist = []

        env.counter = 0

        return env.control_engine.get_full_state()

    def sample_starting_location(self):
        env = self.env
        r_polar, theta_polar, yaw = np.random.random(3)
        r_polar = env.starting_location_sampling_min_radius + r_polar * (
                env.starting_location_sampling_max_radius - env.starting_location_sampling_min_radius)
        theta_polar *= env.starting_location_polar_angle_range
        yaw *= env.starting_location_robot_yaw_range
        return 2.5, 2.5, 0.  # r_polar * np.cos(theta_polar), r_polar * np.sin(theta_polar), yaw

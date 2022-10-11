import numpy as np
import os


class RobotInitializer:
    def __init__(self, robot_env, dynamics_randomization=False):
        self.env = robot_env
        self.initialize(dynamics_randomization)

    def initialize(self, dynamics_randomization):
        env = self.env

        state_est_size = 13
        env.observation_space = np.zeros(state_est_size)
        env.action_space = np.zeros(2)

        #
        env.simulator_max_x = 7.
        env.simulator_max_y = 7.

        # distance between wheels
        env.d = 0.1
        # sampling time
        env.sampling_time = 1e-1
        # simulation time
        env.termination_time = 30.0
        env.number_of_steps = int(env.termination_time / env.sampling_time)
        env.number_of_agents = 1

        env.starting_location_sampling_min_radius = 0.5
        env.starting_location_sampling_max_radius = 3.0
        env.starting_location_polar_angle_range = 2 * np.pi
        env.starting_location_robot_yaw_range = 2 * np.pi

        env.obstacle_location_radius_around_destination = 1.5
        env.obstacle_location_polar_angle_range = 2 * np.pi
        env.obstacle_fatal_zone_radius = 0.15
        env.obstacle_rotation_velocity = 10 # rotations per minutes
        env.obstacle_omega = env.obstacle_rotation_velocity / 60. * 2 * np.pi
        env.obstacle_rotation_velocity_step = env.obstacle_omega * env.sampling_time
        env.static_obstacle = False

        # plant states


        env.final_desired_x = 0.
        env.final_desired_y = 0.

        env.obstacle_x_location, env.obstacle_y_location = self.sample_obstacle_location()
        env.x, env.y, env.theta = self.sample_starting_location()

        env.x_o = env.x
        env.y_o = env.y
        env.theta_o = env.theta

        env.x_dot, env.y_dot, env.theta_dot = 0., 0., 0.
        env.x_dot_o, env.y_dot_o, env.theta_dot_o = env.x_dot, env.y_dot, env.theta_dot

        env.obstacle_x_dot, env.obstacle_y_dot = 0., 0.

        env.distance_from_destination = np.linalg.norm([env.final_desired_x - env.x, env.final_desired_y - env.y])
        env.distance_from_obstacle = np.linalg.norm([env.obstacle_x_location - env.x, env.obstacle_y_location - env.y])
        env.destination_thresh_radius = 0.15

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

        env.obstacle_x_location, env.obstacle_y_location = self.sample_obstacle_location()
        env.x, env.y, env.theta = self.sample_starting_location()

        env.x_o = env.x
        env.y_o = env.y
        env.theta_o = env.theta

        env.x_dot, env.y_dot, env.theta_dot = 0., 0., 0.
        env.x_dot_o, env.y_dot_o, env.theta_dot_o = env.x_dot, env.y_dot, env.theta_dot

        env.obstacle_x_dot, env.obstacle_y_dot = 0., 0.

        env.distance_from_destination = np.linalg.norm([env.final_desired_x - env.x, env.final_desired_y - env.y])
        env.distance_from_obstacle = np.linalg.norm([env.obstacle_x_location - env.x, env.obstacle_y_location - env.y])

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
        env.obstacle_location_history = []

        if env.distance_from_destination < env.obstacle_location_radius_around_destination:
            env.entered_danger_radius = True
        else:
            env.entered_danger_radius = False

        env.x_location_of_obstacle_when_agent_in_danger_radius = 0.
        env.y_location_of_obstacle_when_agent_in_danger_radius = 0.

        env.counter = 0

        return env.control_engine.get_full_state()

    def sample_starting_location(self):
        env = self.env
        yaw = np.random.random()
        yaw *= env.starting_location_robot_yaw_range
        x, y = env.obstacle_x_location, env.obstacle_y_location
        while np.linalg.norm(
                [x - env.obstacle_x_location, y - env.obstacle_y_location]) < env.obstacle_fatal_zone_radius:
            r_polar, theta_polar = np.random.random(2)
            r_polar = env.starting_location_sampling_min_radius + r_polar * (
                    env.starting_location_sampling_max_radius - env.starting_location_sampling_min_radius)
            theta_polar *= env.starting_location_polar_angle_range
            x, y = r_polar * np.cos(theta_polar), r_polar * np.sin(theta_polar)
        return x, y, yaw

    def sample_obstacle_location(self):
        env = self.env
        r_polar = env.obstacle_location_radius_around_destination
        theta_polar = np.random.random()
        theta_polar *= env.obstacle_location_polar_angle_range
        env.obstacle_theta_polar = theta_polar
        return r_polar * np.cos(theta_polar), r_polar * np.sin(theta_polar)

import numpy as np
import os


class RobotInitializer:
    def __init__(self, robot_env, dynamics_randomization=False):
        self.env = robot_env
        self.initialize(dynamics_randomization)

    def initialize(self, dynamics_randomization):
        env = self.env

        state_est_size = 5
        env.observation_space = np.zeros(state_est_size)
        env.action_space = np.zeros(2)

        #
        env.simulator_max_x = 7.
        env.simulator_max_y = 7.


        # plant states
        # distance between wheels
        env.d = 0.1
        # sampling time
        env.sampling_time = 1e-2
        # simulation time
        env.termination_time = 30.0
        env.number_of_steps = int(env.termination_time/env.sampling_time)
        env.number_of_agents = 1

        env.final_desired_x = 10.
        env.final_desired_y = 10.

        env.x = 0
        env.y = 0
        env.theta = 0

        env.x_o = 0
        env.y_o = 0
        env.theta_o = 0


        env.init_distance_sq = (env.final_desired_x - env.x) ** 2 + (env.final_desired_y - env.y) ** 2
        env.distance_from_destination = env.init_distance_sq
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

        env.include_input_disturbance = True

        #history
        env.x_hist = [[env.x, env.y, env.theta]]
        env.x_obs_hist = []

        env.counter = 0



    def reset(self):
        env = self.env

        env.x = 0
        env.y = 0
        env.theta = 0

        env.x_o = 0
        env.y_o = 0
        env.theta_o = 0

        env.init_distance_sq = (env.final_desired_x - env.x) ** 2 + (env.final_desired_y - env.y) ** 2
        env.distance_from_destination = env.init_distance_sq

        env.x_e = 0
        env.y_e = 0

        env.u_l = 0
        env.u_r = 0

        #history
        env.x_hist = [[env.x, env.y, env.theta]]
        env.x_obs_hist = []

        env.counter = 0


        env.final_desired_x = 0.5
        env.final_desired_y = 0.5

        return env.control_engine.get_full_state()

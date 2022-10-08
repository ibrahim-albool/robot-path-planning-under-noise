import numpy as np

from . import RobotInitializer


class RobotControlEngine:
    def __init__(self, robot_env, dynamics_randomization):
        self.env = robot_env
        self.initializer = RobotInitializer(robot_env, dynamics_randomization)

    def processStep(self, action):
        env = self.env

        action = np.clip(action, 0., 1.)
        # action = np.array([0.9,1.])
        action = self.fill_in_gains(action)
        self.step(action)

        # Early termination
        done = self.touched_the_edges() or \
               env.distance_from_destination < env.destination_thresh_radius or \
               env.counter > env.number_of_steps

        # print("edges " + str(self.touched_the_edges()))
        # print("dis " + str(env.distance_from_destination < env.destination_thresh_radius))
        # print("time " + str(env.counter > env.number_of_steps))

        # show the plots
        if done:
            self.plot_curves()

        reward = self.reward()

        return self.get_full_state(), reward, done, {}

    def get_full_state(self):
        env = self.env

        states = np.array([
            env.x_o,
            env.y_o,
            self.normalize_angle(env.theta_o),
            env.x_e,
            env.y_e
        ])
        gain = np.array([1 / (2 * env.simulator_max_x),
                         1 / (2 * env.simulator_max_y),
                         1 / (2 * np.pi),
                         1 / (2 * env.simulator_max_x),
                         1 / (2 * env.simulator_max_y)])
        offset = np.array([0.0,
                           0.0,
                           -0.5,
                           0.0,
                           0.0])
        clip_max = np.array([env.simulator_max_x,
                             env.simulator_max_y,
                             2 * np.pi,
                             env.simulator_max_x,
                             env.simulator_max_y])
        clip_min = np.array([-env.simulator_max_x,
                             -env.simulator_max_y,
                             0.,
                             -env.simulator_max_x,
                             -env.simulator_max_y])
        states = np.clip(states, clip_min, clip_max)
        states = states * gain + offset

        return states

    def fill_in_gains(self, actions):
        gain = np.array([1.,
                         1.])
        offset = np.array([-0.5,
                           -0.5])
        actions = actions * gain + offset
        return actions

    # the NN and the system runs at 100Hz
    def step(self, u):
        env = self.env

        if env.counter == 0:
            env.x_obs_hist.append(self.observer_disturbance([env.x, env.y, env.theta], env.obs_means, env.obs_var))

        env.u_l, env.u_r = u

        env.x, env.y, env.theta = self.dynamics([env.x, env.y, env.theta], u, env.include_input_disturbance)
        env.x_hist.append([env.x, env.y, env.theta])
        env.x_obs_hist.append(self.observer_disturbance([env.x, env.y, env.theta], env.obs_means, env.obs_var))
        env.x_o, env.y_o, env.theta_o = env.x_obs_hist[-1]
        env.x_e = env.final_desired_x - env.x_o
        env.y_e = env.final_desired_y - env.y_o
        env.distance_from_destination = np.sqrt(env.x_e ** 2 + env.y_e ** 2)

        env.counter += 1

    """
        x: states of the model(x,y,theta) x position, y posistion, angle
        u: input velocities (vl,vr) left motor velocity, right motor velocity
        m:  input disturbances (vl_bar,vr_bar) left motor velocity disturbance, right motor velocity disturbance
    """

    def dynamics(self, x, u, include_disturbance=False):
        env = self.env
        # u = np.array([0.5,0.5])
        u = u.reshape(-1, 2)
        u_ = u
        if include_disturbance:
            u_ = self.actuators_disturbance(u, env.inp_means, env.inp_vars)
        # print(u_)
        s = u_.sum(-1) * 0.5 * env.sampling_time
        diff = np.diff(u_, axis=-1) * env.sampling_time / env.d
        diff = diff.reshape(-1, )
        x = np.array(x).reshape(-1, 3)

        x1 = x[:, 0] + s * np.cos(x[:, 2])
        x2 = x[:, 1] + s * np.sin(x[:, 2])
        x3 = x[:, 2] + diff
        return x1[0], x2[0], x3[0]

    def observer_disturbance(self, x, mean, variance):
        x = np.array(x).reshape(-1, 3)
        return np.squeeze(x + np.random.normal(mean, variance, x.shape))

    def actuators_disturbance(self, u, mean, variance):
        return u + np.random.normal(mean, variance, u.shape)

    def normalize_angle(self, theta):
        return theta % (2 * np.pi)

    def reward(self):
        env = self.env
        errors = np.array([np.abs(env.distance_from_destination),
                           env.u_l ** 2,
                           env.u_r ** 2])
        weights = np.array([3.0,
                            1,
                            1])
        exp_weights = np.array([0.9,
                                0.00,
                                0.00])


        edge_penalty = 0.
        reaching_reward = 0.
        if self.touched_the_edges():
            edge_penalty = -3
        if env.distance_from_destination < env.destination_thresh_radius:
            reaching_reward = 0.5

        reward = exp_weights * np.exp(
            - errors * weights)
        # print("error " +str(errors[0]))

        # print("exp reward " + str(reward))
        reward = np.sum(reward) + edge_penalty + reaching_reward - 0.1  # * env.counter / env.number_of_steps
        # print("reward " + str(reward))
        return reward

    def touched_the_edges(self, threshold=0.2):
        env = self.env
        return np.abs(env.x_o - env.simulator_max_x) < threshold or np.abs(
            env.x_o + env.simulator_max_x) < threshold or np.abs(
            env.y_o - env.simulator_max_y) < threshold or np.abs(env.y_o + env.simulator_max_y) < threshold

    def plot_curves(self):
        env = self.env
        import matplotlib.pyplot as plt

        x_hist = np.array(env.x_hist)
        x_obs_hist = np.array(env.x_obs_hist)

        plt.figure('Robot\'s path')

        plt.subplot(311)
        plt.title('Real Position')
        plt.plot(x_hist[:, 0], x_hist[:, 1])

        plt.subplot(312)
        plt.title('Real Position')
        plt.plot(x_obs_hist[:, 0], x_obs_hist[:, 1])

        plt.subplot(313)
        plt.title('Real Angle')
        plt.plot(x_obs_hist[:, 2])

        plt.show()

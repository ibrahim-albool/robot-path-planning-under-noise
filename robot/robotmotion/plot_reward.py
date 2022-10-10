import numpy as np


class RobotControlEngine:
    def __init__(self):
        self.u_l = 0
        self.u_r = 0
        self.x = np.arange(-7, 7.1, 0.01)
        self.y = np.arange(-7, 7.1, 0.01)
        self.xx, self.yy = np.meshgrid(self.x, self.y)
        # self.xx = np.matmul(np.arange(-7, 7.1, 0.01).reshape(-1,1),np.ones_like(np.arange(-7, 7.1, 0.01)).reshape(1,-1))
        # self.yy = self.xx.T
        self.distance_from_destination = np.sqrt(np.square(self.xx) + np.square(self.yy))
        self.obstacle = np.sqrt(np.square(self.xx+2.) + np.square(self.yy+2.))
        self.rewards = self.reward()

    def reward(self):
        edge_penalty = 0.
        reaching_reward = 0.
        # if self.touched_the_edges():
        #     edge_penalty = -3
        # if self.distance_from_destination < self.destination_thresh_radius:
        #     reaching_reward = 0.5

        # reward = 0.9 * np.exp(
        #     - (self.distance_from_destination**2) * 1)
        reward = 1/ (1+self.distance_from_destination)
        # obs = -5*np.exp(-(self.obstacle ** 2) * 1)
        # obs[obs > -0.8] = 0.
        # print()
        # reward += obs

        # print("error " +str(errors[0]))

        # print("exp reward " + str(reward))
        # reward = np.sum(reward) + edge_penalty + reaching_reward - 0.1  # * self.counter / self.number_of_steps
        # print("reward " + str(reward))
        return reward

    def touched_the_edges(self, threshold=0.2):
        return np.abs(self.x_o - self.simulator_max_x) < threshold or np.abs(
            self.x_o + self.simulator_max_x) < threshold or np.abs(
            self.y_o - self.simulator_max_y) < threshold or np.abs(self.y_o + self.simulator_max_y) < threshold


robot = RobotControlEngine()

start_x = 600
start_y = 20
path = [[start_x, start_y]]
current_x = start_x
current_y = start_y
current_reward = robot.rewards[current_x][current_y]
counter = 0
next_x = current_x
next_y = current_y
directions = [[-2, -2], [-1, -2], [0, -2], [1, -2], [2, -2], [2, -1], [2, 0], [2, 1], [2, 2], [1, 2], [0, 2], [-1, 2],
              [-2, 2], [-2, 1], [-2, 0], [-2, -1]]
print(robot.rewards.shape)
while counter < 20000 and (current_x != 705 or current_y != 705):
    for i in directions:
        if current_reward <= robot.rewards[current_x + i[0],current_y + i[1]]:
            next_x = current_x + i[0]
            next_y = current_y + i[1]
            current_reward = robot.rewards[current_x + i[0],current_y + i[1]]
    current_x = next_x
    current_y = next_y
    path.append([current_x, current_y])
    counter += 1
    # print(counter)
path = np.array(path)
robot.rewards[path[:, 0],path[:, 1]] = 0.99

import matplotlib.pyplot as plt
print(path.shape)
#
# print(robot.rewards[path[:, 1],path[:, 0]])
h = plt.contourf(robot.x, robot.y, robot.rewards)
plt.axis('scaled')
plt.colorbar()

# plt.figure("asd")
# plt.plot(path[:, 0], path[:, 1])

plt.show()

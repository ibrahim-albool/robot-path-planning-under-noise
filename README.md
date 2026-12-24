# Robot Path Planning Under Noise

A two-wheeled robot drives to a goal between three obstacles. Its sensors and its wheels are noisy. A small neural network learned to drive it by trial and error, without noise. It still reached the goal in 97.1% of 1,000 noisy test runs.

<p align="center">
  <img src="media/test_runs.gif" alt="Four test runs. The robot drives around the obstacles to the goal while its position reading jumps around the true path." width="600">
</p>

The red line is where the robot really is. The blue dots are where its sensors say it is.

[Project page](https://ibrahim-albool.github.io/path-planning-under-noise/) &nbsp;|&nbsp; [Paper](https://ibrahim-albool.github.io/path-planning-under-noise/paper.pdf) &nbsp;|&nbsp; [More projects](https://ibrahim-albool.github.io)

## Results

| Test | Position noise | Reached the goal |
|---|---|---|
| Low noise, trained without noise | 0.1 m | 97.1% of 1,000 runs |
| High noise, robot starts farther from the obstacles | 0.3 m | 96.4% of 1,000 runs |

A run ends when the position reading is at the goal or at an obstacle. The reading is noisy, so the true position can be off by about the size of the noise.

Training took 350 iterations, about one hour on a laptop processor. The policy is stable after about 150 iterations.

<p align="center">
  <img src="media/training.png" alt="Reward for each training iteration" width="700">
</p>

## How it works

<p align="center">
  <img src="media/start_areas.png" alt="Start areas for the low noise and high noise tests" width="600">
</p>

1. **What it reads.** Ten times per second, the network gets noisy readings of the robot's position, heading and speed, and the distance left to the goal.
2. **What it controls.** It sets the speed of each wheel. There is no separate path planner or controller.
3. **How it learns.** It trains with PPO, a reinforcement learning method. The reward is high for reaching the goal. It drops with time, near obstacles and in collisions.
4. **The network.** Four hidden layers with 32 neurons each. The obstacles stay in the same place, so the network learns where they are.

## Code

| Path | What it does |
|---|---|
| `robot/robotmotion/step_engine.py` | Robot model, noise, reward and end of a run |
| `robot/robotmotion/robot_initializer.py` | Start position, obstacles and noise settings |
| `algos/`, `nn/` | PPO training and neural networks |
| `main.py` | Training and testing |
| `LOG_DIRECTORY/ba7d34-seed0/` | Policy trained without noise |
| `LOG_DIRECTORY/e6cae4-seed0/` | Policy trained with noise |

## Running it

You need Python with PyTorch, NumPy, Ray, TensorBoard and Matplotlib. Run these from the root folder.

```bash
# Train a policy
python main.py ppo --epochs 12 --logdir logs/ppo

# Test a trained policy
python main.py eval LOG_DIRECTORY/ba7d34-seed0/actor.pt
```

The noise settings are in `robot_initializer.py`. They are now set for the high noise test. For the low noise test, use these values.

```python
env.obs_var = [0.1, 0.1, 0.05, 0.1, 0.1, 0.05]
env.inp_vars = [0.1, 0.1]
env.obstacle_start_offset = 0.0
```

## About

This was my course project for Dynamic Systems Learning and Estimation at UNC Charlotte in 2022.

The PPO training code is adapted from the Oregon State University [RSS 2020 repository](https://github.com/osudrl/RSS-2020-learning-memory-based-control). It accompanies this paper: J. Siekmann, S. Valluri, J. Dao, L. Bermillo, H. Duan, A. Fern and J. Hurst, [Learning Memory-Based Control for Human-Scale Bipedal Locomotion](https://arxiv.org/abs/2006.02402), RSS 2020.

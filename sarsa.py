import numpy as np
import gymnasium as gym
import random


env = gym.make("CliffWalking-v1")
starting_state = env.reset()

# Sarsa parameters
gamma = 0.99
alpha = 0.1
epsilon = 0.1   
episodes = 500

#Q-Table initialization
Q = np.zeros((env.observation_space.n, env.action_space.n)) # row=48, col=4


# Epsilon-greedy policy
def epsilon_greedy_policy(Q, state, epsilon):
    if random.uniform(0, 1) < epsilon:
        return env.action_space.sample()  # Explore: select a random action
    else:
        return np.argmax(Q[state])  # Exploit: select the action with max Q-value
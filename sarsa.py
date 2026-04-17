import numpy as np
import gymnasium as gym
import random


class SARSA:
    def __init__(
        self,
        env_name="CliffWalking-v1",
        gamma=0.99,
        alpha=0.1,
        epsilon=0.1,
        episodes=5000,
    ):
        self.env_name = env_name
        self.env = gym.make(env_name)
        self.gamma = gamma
        self.alpha = alpha
        self.epsilon = epsilon
        self.episodes = episodes
        self.Q = np.zeros(
            (self.env.observation_space.n, self.env.action_space.n)
        )  # Q-table initialization

    # Epsilon-greedy policy
    def epsilon_greedy_policy(self, Q, state, epsilon):
        if random.uniform(0, 1) < epsilon:
            return self.env.action_space.sample()  # Explore: select a random action
        else:
            return np.argmax(Q[state])  # Exploit: select the action with max Q-value

    def train(self, render_every=25):
        for episode in range(self.episodes):

            # render = (episode % 25 == 0)  # Render every 100 episodes

            # if render:
            #     env = gym.make(self.env_name, render_mode="human")
            #     print(f"Episode {episode+1} - Rendering enabled")
            # else:
            #     env = gym.make(self.env_name)

            env = gym.make(self.env_name)
            done = False
            state, _ = env.reset()
            action = self.epsilon_greedy_policy(self.Q, state, self.epsilon)
            total_reward = 0
            episode_length = 0

            while not done:
                next_state, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
                next_action = self.epsilon_greedy_policy(
                    self.Q, next_state, self.epsilon
                )

                # Update Q-value using Sarsa update rule
                self.Q[state, action] += self.alpha * (
                    reward
                    + self.gamma * self.Q[next_state][next_action]
                    - self.Q[state][action]
                )

                state = next_state
                action = next_action

                total_reward += reward
                episode_length += 1

            print(
                f"Episode: {episode+1}, Total Reward: {total_reward}, Episode Length: {episode_length}"
            )
            env.close()

    def test(self):
        env = gym.make(self.env_name, render_mode="human")
        state, _ = env.reset()
        done = False
        total_reward = 0
        episode_length = 0

        while not done:
            action = np.argmax(
                self.Q[state]
            )  # Select the action with the highest Q-value
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            state = next_state
            total_reward += reward
            episode_length += 1

        print(f"Total Reward: {total_reward}, Episode Length: {episode_length}")
        env.close()

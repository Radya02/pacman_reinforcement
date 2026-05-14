import numpy as np
import pickle
import os
from environment import NUM_ACTIONS


class QLearningAgent:
    def __init__(
        self,
        learning_rate=0.1,     # lr: насколько быстро меняем Q-значения
        discount_factor=0.95,  # gamma: важность будущих наград (0–1)
        epsilon=1.0,           # начальная вероятность случайного действия
        epsilon_min=0.05,      # минимальный epsilon (всегда чуть исследуем)
        epsilon_decay=0.995,   # множитель уменьшения epsilon
    ):
        self.lr            = learning_rate
        self.gamma         = discount_factor
        self.epsilon       = epsilon
        self.epsilon_min   = epsilon_min
        self.epsilon_decay = epsilon_decay

        
        self.q_table = {}

      
        self.episode_rewards = []
        self.episode_scores  = []  

    def _get_q(self, state):
        if state not in self.q_table:
            self.q_table[state] = np.zeros(NUM_ACTIONS)
        return self.q_table[state]

    def choose_action(self, state):
        if np.random.random() < self.epsilon:
            return np.random.randint(NUM_ACTIONS)
        else:
            return int(np.argmax(self._get_q(state)))

    def update(self, state, action, reward, next_state, done):
        current_q = self._get_q(state)[action]

        if done:
            target = reward
        else:
            target = reward + self.gamma * np.max(self._get_q(next_state))

        self.q_table[state][action] += self.lr * (target - current_q)

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def save(self, path="q_table.pkl"):
        data = {
            "q_table":         self.q_table,
            "episode_rewards": self.episode_rewards,
            "episode_scores":  self.episode_scores,
            "epsilon":         self.epsilon,
        }
        with open(path, "wb") as f:
            pickle.dump(data, f)
        print(f"[Сохранено] {path} | состояний: {len(self.q_table)} | "
              f"эпизодов: {len(self.episode_rewards)}")

    def load(self, path="q_table.pkl"):
        if not os.path.exists(path):
            print("[Агент] Q-таблица не найдена, начинаем с нуля.")
            return False
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.q_table         = data.get("q_table", {})
        self.episode_rewards = data.get("episode_rewards", [])
        self.episode_scores  = data.get("episode_scores", [])
        self.epsilon         = data.get("epsilon", self.epsilon_min)
        print(f"[Загружено] состояний: {len(self.q_table)} | "
              f"эпизодов: {len(self.episode_rewards)} | "
              f"epsilon: {self.epsilon:.4f}")
        return True

    def get_stats(self):
        r = self.episode_rewards
        s = self.episode_scores
        return {
            "episodes":       len(r),
            "q_table_size":   len(self.q_table),
            "epsilon":        round(self.epsilon, 4),
            "avg_reward_100": round(float(np.mean(r[-100:])), 2) if r else 0,
            "best_reward":    round(float(max(r)), 2) if r else 0,
            "last_reward":    round(float(r[-1]), 2) if r else 0,
            "avg_food_100":   round(float(np.mean(s[-100:])), 2) if s else 0,
        }

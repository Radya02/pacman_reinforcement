import argparse
import time
from environment import PacmanEnv
from agent import QLearningAgent
from utils import print_progress, moving_average


def train(episodes=500, save_path="q_table.pkl", verbose=True):
    env   = PacmanEnv()
    agent = QLearningAgent()
    agent.load(save_path)  # загружаем предыдущий прогресс если есть

    start = time.time()

    for episode in range(1, episodes + 1):
        state        = env.reset()
        total_reward = 0
        food_eaten   = 0

        while True:
            # Выбор действия
            action = agent.choose_action(state)

            # Шаг в среде
            next_state, reward, done = env.step(action)

            # Обучение агента
            agent.update(state, action, reward, next_state, done)

            total_reward += reward
            if reward in (10, 20):  # REWARD_DOT или REWARD_PELLET
                food_eaten += 1

            state = next_state

            if done:
                break

        # Запоминаем результат эпизода
        agent.episode_rewards.append(total_reward)
        agent.episode_scores.append(food_eaten)

        # Уменьшаем epsilon
        agent.decay_epsilon()

        # Прогресс каждые 50 эпизодов
        if verbose and episode % 50 == 0:
            avg = moving_average(agent.episode_rewards, 50)[-1]
            print_progress(episode, episodes, avg, agent.epsilon,
                           len(agent.q_table), food_eaten)

    agent.save(save_path)
    elapsed = time.time() - start

    if verbose:
        print(f"\n✅ Обучение завершено!")
        print(f"   Время:           {elapsed:.1f} сек")
        print(f"   Эпизодов:        {episodes}")
        print(f"   Q-состояний:     {len(agent.q_table)}")
        print(f"   Финальный ε:     {agent.epsilon:.4f}")
        best = max(agent.episode_rewards)
        print(f"   Лучшая награда:  {best:.1f}")

    return agent


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=500,
                        help="Количество эпизодов (по умолчанию 500)")
    args = parser.parse_args()
    train(episodes=args.episodes)

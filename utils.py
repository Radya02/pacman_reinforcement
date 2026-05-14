import numpy as np
import os


def moving_average(values, window=50):
    if not values:
        return []
    result = []
    for i in range(len(values)):
        start = max(0, i - window + 1)
        result.append(float(np.mean(values[start:i+1])))
    return result


def print_progress(episode, total, avg_reward, epsilon, q_size, food=0):
    bar_len = 25
    filled  = int(bar_len * episode / total)
    bar     = "█" * filled + "░" * (bar_len - filled)
    print(
        f"[{bar}] {episode:>5}/{total} | "
        f"Avg: {avg_reward:>8.1f} | "
        f"Еда: {food:>3} | "
        f"ε: {epsilon:.3f} | "
        f"Q: {q_size}"
    )


def get_chart_data(rewards, scores, window=30):
    if not rewards:
        return {"labels": [], "rewards": [], "scores": []}

    n      = len(rewards)
    labels = list(range(1, n + 1))
    sr     = moving_average(rewards, window)
    ss     = moving_average(scores,  window)

    step = max(1, n // 300)
    return {
        "labels":  labels[::step],
        "rewards": [round(v, 2) for v in sr[::step]],
        "scores":  [round(v, 2) for v in ss[::step]],
    }

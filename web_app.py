import threading
import os
from flask import Flask, render_template, jsonify, request
from agent import QLearningAgent
from utils import get_chart_data
from train import train as run_training

app = Flask(__name__)

Q_TABLE_PATH = "q_table.pkl"
_is_training = False
_lock        = threading.Lock()


def load_agent():
    a = QLearningAgent()
    a.load(Q_TABLE_PATH)
    return a


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/stats")
def api_stats():
    agent = load_agent()
    return jsonify({
        "stats": agent.get_stats(),
        "chart": get_chart_data(agent.episode_rewards, agent.episode_scores),
    })


@app.route("/api/train", methods=["POST"])
def api_train():
    global _is_training
    if _is_training:
        return jsonify({"status": "error", "message": "Уже обучается"})

    data     = request.get_json() or {}
    episodes = max(10, min(int(data.get("episodes", 300)), 2000))

    def bg():
        global _is_training
        _is_training = True
        try:
            run_training(episodes=episodes,
                         save_path=Q_TABLE_PATH, verbose=False)
        finally:
            _is_training = False

    threading.Thread(target=bg, daemon=True).start()
    return jsonify({"status": "started", "episodes": episodes})


@app.route("/api/status")
def api_status():
    return jsonify({"is_training": _is_training})


@app.route("/api/qtable")
def api_qtable():
    agent   = load_agent()
    preview = []
    dirs    = ["↑", "↓", "←", "→"]
    for state, q in list(agent.q_table.items())[:12]:
        preview.append({
            "state": str(state),
            "up":    round(float(q[0]), 2),
            "down":  round(float(q[1]), 2),
            "left":  round(float(q[2]), 2),
            "right": round(float(q[3]), 2),
            "best":  dirs[int(q.argmax())],
        })
    return jsonify(preview)


if __name__ == "__main__":
    os.makedirs("static/img", exist_ok=True)
    app.run(debug=True, host="0.0.0.0", port=5000, use_reloader=False)

"""
environment.py — Игровая среда на основе оригинальной карты Pacman (уровень 1).

Карта взята напрямую из вашего кода (LEVEL_LAYOUTS[0]).
Агент движется по клеткам (tile-based) — стандарт для Q-Learning.

Обозначения клеток:
  0 = пустая клетка (проходимая)
  1 = стена
  2 = еда (dot)
  3 = power pellet
  4 = старт пакмана
  5,6,7,8 = старт призраков
"""

import numpy as np

# ========================
# КАРТА — УРОВЕНЬ 1
# (точная копия из вашего LEVEL_LAYOUTS[0])
# ========================
LEVEL_1 = [
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 1],
    [1, 2, 1, 1, 2, 1, 1, 1, 2, 1, 1, 2, 1, 1, 1, 2, 1, 1, 2, 1],
    [1, 3, 1, 1, 2, 1, 1, 1, 2, 1, 1, 2, 1, 1, 1, 2, 1, 1, 3, 1],
    [1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1],
    [1, 2, 1, 1, 2, 1, 2, 1, 1, 1, 1, 1, 1, 2, 1, 2, 1, 1, 2, 1],
    [1, 2, 2, 2, 2, 1, 2, 2, 2, 1, 1, 2, 2, 2, 1, 2, 2, 2, 2, 1],
    [1, 1, 1, 1, 2, 1, 1, 1, 0, 1, 1, 0, 1, 1, 1, 2, 1, 1, 1, 1],
    [0, 0, 0, 1, 2, 1, 0, 0, 0, 5, 6, 0, 0, 0, 1, 2, 1, 0, 0, 0],
    [1, 1, 1, 1, 2, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1, 2, 1, 1, 1, 1],
    [0, 0, 0, 0, 2, 0, 0, 1, 7, 8, 0, 0, 1, 0, 0, 2, 0, 0, 0, 0],
    [1, 1, 1, 1, 2, 1, 0, 1, 1, 1, 1, 1, 1, 0, 1, 2, 1, 1, 1, 1],
    [0, 0, 0, 1, 2, 1, 0, 0, 0, 4, 0, 0, 0, 0, 1, 2, 1, 0, 0, 0],
    [1, 1, 1, 1, 2, 1, 0, 1, 1, 1, 1, 1, 1, 0, 1, 2, 1, 1, 1, 1],
    [1, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 1],
    [1, 2, 1, 1, 2, 1, 1, 1, 2, 1, 1, 2, 1, 1, 1, 2, 1, 1, 2, 1],
    [1, 3, 2, 1, 2, 2, 2, 2, 2, 0, 0, 2, 2, 2, 2, 2, 1, 2, 3, 1],
    [1, 1, 2, 1, 2, 1, 2, 1, 1, 1, 1, 1, 1, 2, 1, 2, 1, 2, 1, 1],
    [1, 2, 2, 2, 2, 1, 2, 2, 2, 1, 1, 2, 2, 2, 1, 2, 2, 2, 2, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
]

ROWS = len(LEVEL_1)
COLS = len(LEVEL_1[0])

# 4 действия: вверх, вниз, влево, вправо
ACTIONS = {
    0: (-1,  0),  # вверх
    1: ( 1,  0),  # вниз
    2: ( 0, -1),  # влево
    3: ( 0,  1),  # вправо
}
NUM_ACTIONS = 4
ACTION_NAMES = ["вверх", "вниз", "влево", "вправо"]

# ========================
# НАГРАДЫ
# ========================
REWARD_DOT       =  10   # съел обычную еду
REWARD_PELLET    =  20   # съел power pellet
REWARD_WIN       =  50   # вся еда собрана
REWARD_LOSE      = -100  # столкнулся с призраком
REWARD_STEP      =  -1   # просто шаг (штраф за медлительность)
REWARD_WALL      =  -2   # попытка пройти сквозь стену

# Клетки, которые считаются проходимыми для пакмана
# Включаем 5-8 (старты призраков) — они тоже проходимые клетки
PASSABLE = {0, 2, 3, 4, 5, 6, 7, 8}
# Призраки не ходят только сквозь стены
GHOST_PASSABLE = {0, 2, 3, 4, 5, 6, 7, 8}


def _find_starts(layout):
    """Находим стартовые позиции пакмана и призраков из карты."""
    pacman_start = None
    ghost_starts = []
    for r, row in enumerate(layout):
        for c, cell in enumerate(row):
            if cell == 4:
                pacman_start = (r, c)
            elif cell in (5, 6, 7, 8):
                ghost_starts.append((r, c))
    return pacman_start, ghost_starts


# Стартовые позиции (вычисляем один раз)
PACMAN_START, GHOST_STARTS = _find_starts(LEVEL_1)


class PacmanEnv:
    """
    Среда Pacman для Q-Learning агента.

    Агент движется по клеткам (tile-based), а не пиксельно.
    Это упрощает определение состояний и обновление Q-таблицы.

    STATE (состояние) — кортеж из 7 значений:
        (pac_r, pac_c,           — позиция пакмана (строка, столбец)
         ghost_r, ghost_c,       — позиция БЛИЖАЙШЕГО призрака
         dir_r, dir_c,           — направление к ближайшему призраку (-1/0/1)
         food_nearby)            — есть ли еда в соседних клетках (0/1/2/3/4)

    Такое состояние компактно и хорошо обучается.
    """

    def __init__(self):
        self.rows = ROWS
        self.cols = COLS
        self.reset()

    # --------------------------------------------------
    def reset(self):
        """Сброс в начальное состояние."""
        # Копируем карту (чтобы можно было убирать еду)
        self.grid = [row[:] for row in LEVEL_1]

        self.pacman = list(PACMAN_START)

        # Берём только ближайшего призрака для состояния,
        # но двигаем всех (реалистичнее, сложнее для агента)
        self.ghosts = [list(pos) for pos in GHOST_STARTS]

        # Считаем всю еду на карте
        self.total_food = sum(
            row.count(2) + row.count(3) for row in self.grid
        )
        self.food_eaten = 0
        self.done       = False
        self.steps      = 0

        return self._get_state()

    # --------------------------------------------------
    def _get_state(self):
        """
        Формируем состояние агента.

        Ключевой момент: состояние должно быть достаточно информативным,
        чтобы агент мог принять хорошее решение, но не слишком большим,
        чтобы Q-таблица не была гигантской.
        """
        pr, pc = self.pacman

        # Ближайший призрак (по манхэттенскому расстоянию)
        nearest = min(
            self.ghosts,
            key=lambda g: abs(g[0] - pr) + abs(g[1] - pc)
        )
        gr, gc = nearest

        # Направление к призраку: -1, 0, или +1
        dir_r = 0 if gr == pr else (1 if gr > pr else -1)
        dir_c = 0 if gc == pc else (1 if gc > pc else -1)

        # Сколько соседних клеток с едой (0–4)
        food_nearby = 0
        for dr, dc in ACTIONS.values():
            nr, nc = pr + dr, pc + dc
            if 0 <= nr < self.rows and 0 <= nc < self.cols:
                if self.grid[nr][nc] in (2, 3):
                    food_nearby += 1

        return (pr, pc, gr, gc, dir_r, dir_c, food_nearby)

    # --------------------------------------------------
    def step(self, action):
        """
        Выполняем действие агента.

        Возвращает: (next_state, reward, done)
        """
        if self.done:
            return self._get_state(), 0, True

        self.steps += 1
        dr, dc = ACTIONS[action]
        pr, pc = self.pacman

        new_r = pr + dr
        new_c = pc + dc

        # Проверяем границы и стены
        if not self._is_passable(new_r, new_c):
            # Штраф за удар в стену, позиция не меняется
            return self._get_state(), REWARD_WALL, False

        # Двигаем пакмана
        self.pacman = [new_r, new_c]
        reward = REWARD_STEP

        # Проверяем клетку
        cell = self.grid[new_r][new_c]
        if cell == 2:   # обычная еда
            self.grid[new_r][new_c] = 0
            self.food_eaten += 1
            reward = REWARD_DOT
        elif cell == 3:  # power pellet
            self.grid[new_r][new_c] = 0
            self.food_eaten += 1
            reward = REWARD_PELLET

        # Победа?
        if self.food_eaten >= self.total_food:
            self.done = True
            return self._get_state(), REWARD_WIN, True

        # Проверка столкновения ДО движения призраков
        # (пакман мог зайти на клетку призрака)
        for ghost in self.ghosts:
            if self.pacman == ghost:
                self.done = True
                return self._get_state(), REWARD_LOSE, True

        # Двигаем всех призраков
        self._move_ghosts()

        # Проверка столкновения ПОСЛЕ движения призраков
        # (призрак мог зайти на клетку пакмана)
        for ghost in self.ghosts:
            if self.pacman == ghost:
                self.done = True
                return self._get_state(), REWARD_LOSE, True

        # Лимит шагов (чтобы эпизод не длился вечно)
        if self.steps >= 500:
            self.done = True
            return self._get_state(), reward, True

        return self._get_state(), reward, False

    # --------------------------------------------------
    def _move_ghosts(self):
        """
        Двигаем всех призраков случайно по доступным клеткам.
        Призраки не могут ходить сквозь стены.
        """
        for ghost in self.ghosts:
            gr, gc = ghost
            possible = []
            for dr, dc in ACTIONS.values():
                nr, nc = gr + dr, gc + dc
                if self._is_ghost_passable(nr, nc):
                    possible.append([nr, nc])
            if possible:
                idx = np.random.randint(len(possible))
                ghost[0], ghost[1] = possible[idx]

    # --------------------------------------------------
    def _is_passable(self, r, c):
        """Пакман может пройти в клетку?"""
        if not (0 <= r < self.rows and 0 <= c < self.cols):
            return False
        # Только явно разрешённые клетки — стена (1) всегда блокирует
        return self.grid[r][c] in PASSABLE

    def _is_ghost_passable(self, r, c):
        """Призрак может пройти в клетку?"""
        if not (0 <= r < self.rows and 0 <= c < self.cols):
            return False
        return self.grid[r][c] != 1  # призраки не ходят только сквозь стены

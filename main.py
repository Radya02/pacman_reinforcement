import os
import math
import pygame
from environment import PacmanEnv, ROWS, COLS
from agent import QLearningAgent

CELL      = 36          # пикселей на клетку
TABLE_W   = 260         # ширина панели с таблицей обучения
PANEL_H   = 60          # высота нижней панели (счёт/статус)
MAP_W     = COLS * CELL
MAP_H     = ROWS * CELL
WIN_W     = MAP_W + TABLE_W
WIN_H     = MAP_H + PANEL_H
FPS       = 8           # шагов в секунду

# Цвета
BLACK     = (0,   0,   0)
DARK      = (12,  12,  28)
BLUE      = (33,  33, 200)
BLUE_DK   = (0,   0,  80)
WHITE     = (255, 255, 255)
YELLOW    = (255, 255,   0)
RED       = (220,  50,  50)
GREEN     = (0,  210,  120)
GRAY      = (110, 110, 140)
PELLET_C  = (255, 210,  50)
DOT_C     = (190, 190,  90)
TABLE_BG  = (8,   8,   20)
TABLE_HDR = (20,  20,  50)
BORDER    = (40,  40,  80)

Q_TABLE_PATH  = "q_table.pkl"
MAX_TABLE_ROWS = 18   # сколько строк истории показывать

sprites = {}

def load_sprites():
    sz = (CELL - 4, CELL - 4)

    def try_load(name, color):
        if os.path.exists(name):
            img = pygame.image.load(name).convert_alpha()
            return pygame.transform.scale(img, sz)
        surf = pygame.Surface(sz, pygame.SRCALPHA)
        pygame.draw.circle(surf, color, (sz[0]//2, sz[1]//2), sz[0]//2 - 2)
        return surf

    result = {
        "pac_open":   try_load("pacman.png",        YELLOW),
        "pac_closed": try_load("pacman_closed.png", YELLOW),
        "ghost":      try_load("ghost.webp",        RED),
        "dot":        None,
    }
    if os.path.exists("dot.png"):
        img = pygame.image.load("dot.png").convert_alpha()
        result["dot"] = pygame.transform.scale(img, (8, 8))
    return result


def cell_to_px(r, c):
    return c * CELL + CELL // 2, r * CELL + CELL // 2

def draw_map(screen, grid):
    t = pygame.time.get_ticks()
    for r, row in enumerate(grid):
        for c, val in enumerate(row):
            x, y = c * CELL, r * CELL
            rect = pygame.Rect(x, y, CELL, CELL)
            if val == 1:
                pygame.draw.rect(screen, BLUE, rect)
                pygame.draw.rect(screen, BLUE_DK, rect, 1)
            else:
                pygame.draw.rect(screen, BLACK, rect)
                if val == 2:
                    cx, cy = x + CELL//2, y + CELL//2
                    if sprites["dot"]:
                        screen.blit(sprites["dot"], (cx - 4, cy - 4))
                    else:
                        pygame.draw.circle(screen, DOT_C, (cx, cy), 3)
                elif val == 3:
                    cx, cy = x + CELL//2, y + CELL//2
                    rs = 6 + int(3 * abs(math.sin(t * 0.004)))
                    pygame.draw.circle(screen, PELLET_C, (cx, cy), rs)


def draw_sprite(screen, sprite, px, py, angle=0):
    rot = pygame.transform.rotate(sprite, angle)
    r   = rot.get_rect(center=(px, py))
    screen.blit(rot, r.topleft)


def draw_bottom_panel(screen, font, score, food, total_food, episode):
    py = MAP_H
    pygame.draw.rect(screen, DARK, (0, py, MAP_W, PANEL_H))
    pygame.draw.line(screen, BORDER, (0, py), (MAP_W, py), 1)

    items = [
        (f"Score: {score}",           WHITE,  10),
        (f"Еда: {food}/{total_food}", GREEN,  150),
        (f"Эпизод: {episode}",        YELLOW, 290),
        ("ESC — выход",               GRAY,   420),
    ]
    for text, color, x in items:
        screen.blit(font.render(text, True, color), (x, py + 8))

    # Прогресс-бар еды
    bx, by, bw, bh = 10, py + 36, MAP_W - 20, 12
    pct = food / max(total_food, 1)
    pygame.draw.rect(screen, (30, 30, 60), (bx, by, bw, bh), border_radius=4)
    if pct > 0:
        pygame.draw.rect(screen, GREEN,
                         (bx, by, int(bw * pct), bh), border_radius=4)


def draw_training_table(screen, font_hdr, font_row, history, epsilon, q_size):
    x0 = MAP_W
    pygame.draw.rect(screen, TABLE_BG, (x0, 0, TABLE_W, WIN_H))
    pygame.draw.line(screen, BORDER, (x0, 0), (x0, WIN_H), 1)

    # Заголовок панели
    pygame.draw.rect(screen, TABLE_HDR, (x0, 0, TABLE_W, 28))
    screen.blit(font_hdr.render("История обучения", True, YELLOW), (x0 + 8, 6))

    # Заголовки столбцов
    pygame.draw.rect(screen, (15, 15, 40), (x0, 28, TABLE_W, 22))
    hdrs = [("Эп.",     x0 + 6),
            ("Награда", x0 + 50),
            ("Еда",     x0 + 160),
            ("Итог",    x0 + 205)]
    for txt, cx in hdrs:
        screen.blit(font_row.render(txt, True, GRAY), (cx, 32))
    pygame.draw.line(screen, BORDER, (x0, 50), (x0 + TABLE_W, 50), 1)

    # Строки истории — последние MAX_TABLE_ROWS
    rows = history[-MAX_TABLE_ROWS:]
    for i, (ep, reward, food) in enumerate(rows):
        y = 54 + i * 20

        if i % 2 == 0:
            pygame.draw.rect(screen, (12, 12, 32), (x0, y - 2, TABLE_W, 20))

        # Цвет по результату
        if reward >= 50:
            row_c  = GREEN
            result = "WIN"
        elif reward <= -80:
            row_c  = RED
            result = "LOSE"
        else:
            row_c  = (160, 160, 200)
            result = "TIME"

        screen.blit(font_row.render(str(ep),            True, GRAY),    (x0 + 6,   y))
        screen.blit(font_row.render(f"{reward:>7.0f}",  True, row_c),   (x0 + 44,  y))
        screen.blit(font_row.render(str(food),          True, GREEN),   (x0 + 162, y))
        screen.blit(font_row.render(result,             True, row_c),   (x0 + 205, y))

    # Разделитель перед статистикой
    stat_y = WIN_H - 100
    pygame.draw.line(screen, BORDER, (x0, stat_y), (x0 + TABLE_W, stat_y), 1)

    # Сводная статистика
    if history:
        last50 = history[-50:]
        avg_r  = sum(r for _, r, _ in last50) / len(last50)
        avg_f  = sum(f for _, _, f in last50) / len(last50)
        wins   = sum(1 for _, r, _ in history if r >= 50)
        stats  = [
            (f"Эпизодов:    {len(history)}",   WHITE),
            (f"Avg reward:  {avg_r:>7.1f}",    YELLOW),
            (f"Avg еда:     {avg_f:>7.1f}",    GREEN),
            (f"Побед:       {wins}",            GREEN),
            (f"Q-состояний: {q_size}",          GRAY),
            (f"Epsilon:     {epsilon:.4f}",     GRAY),
        ]
    else:
        stats = [
            ("Q-таблица не найдена.", RED),
            ("Запустите train.py", GRAY),
            (f"Epsilon: {epsilon:.4f}", GRAY),
        ]

    for i, (txt, color) in enumerate(stats):
        screen.blit(font_row.render(txt, True, color),
                    (x0 + 6, stat_y + 6 + i * 16))


def run_visual(q_table_path=Q_TABLE_PATH):
    global sprites

    pygame.init()
    screen = pygame.display.set_mode((WIN_W, WIN_H))
    pygame.display.set_caption("Pacman — Q-Learning")
    clock = pygame.time.Clock()

    font_hdr = pygame.font.SysFont("Arial",    14, bold=True)
    font_row = pygame.font.SysFont("Consolas", 12)
    font_big = pygame.font.SysFont("Arial",    38, bold=True)
    font_pan = pygame.font.SysFont("Arial",    15, bold=True)

    sprites = load_sprites()

    env   = PacmanEnv()
    agent = QLearningAgent()
    agent.load(q_table_path)
    agent.epsilon = 0.05  # демо: минимум случайности

    episode    = 1
    score      = 0
    food_eaten = 0
    state      = env.reset()

    # Восстанавливаем историю из файла агента
    history = []
    for i, (r, f) in enumerate(zip(agent.episode_rewards,
                                    agent.episode_scores), 1):
        history.append((i, r, f))

    # Анимация пакмана
    pac_px, pac_py = cell_to_px(*env.pacman)
    pac_angle  = 0
    anim_frame = 0

    running = True
    while running:

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False

        # ── Шаг агента ──
        action = agent.choose_action(state)
        next_state, reward, done = env.step(action)
        score += reward
        if reward in (10, 20):
            food_eaten += 1
        state = next_state

        # Угол поворота пакмана по направлению действия
        pac_angle = {0: 90, 1: 270, 2: 180, 3: 0}[action]

        # Плавное движение к целевой клетке
        tx, ty = cell_to_px(*env.pacman)
        pac_px += (tx - pac_px) * 0.55
        pac_py += (ty - pac_py) * 0.55
        anim_frame = (anim_frame + 1) % 6

        # ── Отрисовка ──
        screen.fill(BLACK)
        draw_map(screen, env.grid)

        # Призраки
        for ghost in env.ghosts:
            gx, gy = cell_to_px(*ghost)
            draw_sprite(screen, sprites["ghost"], gx, gy)

        # Пакман
        pac_spr = sprites["pac_open"] if anim_frame < 3 else sprites["pac_closed"]
        draw_sprite(screen, pac_spr, int(pac_px), int(pac_py), pac_angle)

        draw_bottom_panel(screen, font_pan, int(score),
                          food_eaten, env.total_food, episode)
        draw_training_table(screen, font_hdr, font_row,
                            history, agent.epsilon, len(agent.q_table))

        pygame.display.flip()
        clock.tick(FPS)

        # ── Конец эпизода ──
        if done:
            history.append((episode, round(score), food_eaten))

            # Пауза только при победе — при проигрыше мгновенный рестарт
            if reward >= 50:
                msg = font_big.render("ПОБЕДА!", True, GREEN)
                screen.blit(msg, (MAP_W//2 - msg.get_width()//2,
                                  MAP_H//2 - msg.get_height()//2))
                pygame.display.flip()
                pygame.time.wait(800)

            # Мгновенный рестарт
            episode   += 1
            score      = 0
            food_eaten = 0
            state      = env.reset()
            pac_px, pac_py = cell_to_px(*env.pacman)

    pygame.quit()


if __name__ == "__main__":
    run_visual()

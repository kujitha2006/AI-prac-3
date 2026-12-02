import heapq
import random
import time
import matplotlib.pyplot as plt

# ---------------- Configuration ----------------
ROWS = 20
COLS = 20
START = (0, 0)
GOAL = (19, 19)
OBSTACLE_PROBABILITY = 0.20
RANDOM_SEED = 42

random.seed(RANDOM_SEED)


# ---------------- Create Grid ----------------
def create_grid(rows, cols, obstacle_probability, start, goal):
    grid = []

    for r in range(rows):
        row = []

        for c in range(cols):
            if (r, c) == start or (r, c) == goal:
                row.append(0)
            elif random.random() < obstacle_probability:
                row.append(1)
            else:
                row.append(0)

        grid.append(row)

    return grid


grid = create_grid(ROWS, COLS, OBSTACLE_PROBABILITY, START, GOAL)


# ---------------- Heuristic Function ----------------
def manhattan_distance(node, goal):
    x1, y1 = node
    x2, y2 = goal

    return abs(x1 - x2) + abs(y1 - y2)


# ---------------- Get Valid Neighbours ----------------
def get_neighbors(node, grid):
    row, col = node

    directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    neighbors = []

    rows, cols = len(grid), len(grid[0])

    for dr, dc in directions:
        nr, nc = row + dr, col + dc

        if 0 <= nr < rows and 0 <= nc < cols and grid[nr][nc] == 0:
            neighbors.append((nr, nc))

    return neighbors


# ---------------- Reconstruct Path ----------------
def reconstruct_path(came_from, current):
    path = [current]

    while current in came_from:
        current = came_from[current]
        path.append(current)

    path.reverse()

    return path


# ---------------- A* Search Algorithm ----------------
def a_star(grid, start, goal):
    start_time = time.perf_counter()

    open_set = []
    counter = 0

    initial_h = manhattan_distance(start, goal)
    heapq.heappush(open_set, (initial_h, counter, start))

    came_from = {}
    g_score = {start: 0}
    f_score = {start: initial_h}

    closed_set = set()
    explored_nodes = []

    while open_set:
        current_f, _, current = heapq.heappop(open_set)

        if current in closed_set:
            continue

        closed_set.add(current)
        explored_nodes.append(current)

        if current == goal:
            path = reconstruct_path(came_from, current)

            return {
                "path": path,
                "explored": explored_nodes,
                "g_score": g_score,
                "f_score": f_score,
                "execution_time": time.perf_counter() - start_time,
                "success": True
            }

        for neighbor in get_neighbors(current, grid):
            if neighbor in closed_set:
                continue

            tentative_g = g_score[current] + 1

            if neighbor not in g_score or tentative_g < g_score[neighbor]:
                came_from[neighbor] = current
                g_score[neighbor] = tentative_g

                h = manhattan_distance(neighbor, goal)
                f_score[neighbor] = tentative_g + h

                counter += 1

                heapq.heappush(
                    open_set,
                    (tentative_g + h, counter, neighbor)
                )

    return {
        "path": [],
        "explored": explored_nodes,
        "g_score": g_score,
        "f_score": f_score,
        "execution_time": time.perf_counter() - start_time,
        "success": False
    }


# ---------------- Run A* ----------------
result = a_star(grid, START, GOAL)

print("\n----- A* SEARCH RESULTS -----")
print(f"Path Found     : {result['success']}")
print(f"Path Length    : {len(result['path']) - 1}")
print(f"Nodes Explored : {len(result['explored'])}")
print(f"Execution Time : {result['execution_time']:.6f} seconds")


# ---------------- Visualization ----------------
def visualize_grid(grid, start, goal, result):
    plt.figure(figsize=(10, 10))

    plt.imshow(grid, cmap="Greys", origin="upper")

    # Display explored nodes
    for node in result["explored"]:
        plt.scatter(node[1], node[0], color="yellow", s=15)

    # Display final path
    if result["success"]:
        path_x = [node[1] for node in result["path"]]
        path_y = [node[0] for node in result["path"]]

        plt.plot(path_x, path_y, color="blue", linewidth=2, label="Final Path")

    # Display start and goal
    plt.scatter(start[1], start[0], color="green", s=100, label="Start")
    plt.scatter(goal[1], goal[0], color="red", s=100, label="Goal")

    plt.title("A* Search Algorithm - Pathfinding")
    plt.xlabel("Columns")
    plt.ylabel("Rows")
    plt.legend()
    plt.grid(True)
    plt.show()


visualize_grid(grid, START, GOAL, result)


# f(n) = g(n) + h(n)
# g(n) = Actual cost from START to current node
# h(n) = Manhattan distance heuristic estimate to GOAL

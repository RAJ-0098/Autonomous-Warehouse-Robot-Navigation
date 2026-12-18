
"""
AUTONOMOUS WAREHOUSE ROBOT
PHASE 2: WAREHOUSE MAP + A* + LIDAR

Grid: 20 x 16
Cell resolution: 0.5 metres
Movement: 8-connected
LiDAR: 360 degrees
Safety distance: 0.55 metres
"""

import heapq
import math
import numpy as np
import matplotlib.pyplot as plt


# ==========================================================
# 1. WAREHOUSE CONFIGURATION
# ==========================================================

ROWS = 20
COLS = 16

CELL_SIZE = 0.5

D_SAFE = 0.55
LIDAR_MAX_RANGE = 5.0
LIDAR_STEP = 0.02

START = (14, 1)
TARGET = (1, 15)
DISPATCH = (18, 14)


# ==========================================================
# 2. WAREHOUSE MAP
# ==========================================================

class WarehouseMap:

    def __init__(self):

        self.grid = np.zeros(
            (ROWS, COLS),
            dtype=np.uint8
        )

        self.racks = {}

        self.create_racks()

    def add_rack(self, name, row_start, row_end,
                 col_start, col_end):

        self.grid[
            row_start:row_end + 1,
            col_start:col_end + 1
        ] = 1

        self.racks[name] = (
            row_start,
            row_end,
            col_start,
            col_end
        )

    def create_racks(self):

        self.add_rack("Rack A1", 2, 5, 3, 5)
        self.add_rack("Rack A2", 7, 10, 3, 5)
        self.add_rack("Rack A3", 12, 15, 3, 5)

        self.add_rack("Rack B1", 2, 5, 10, 12)
        self.add_rack("Rack B2", 7, 10, 10, 12)
        self.add_rack("Rack B3", 12, 15, 10, 12)

    def is_valid(self, position):

        row, col = position

        return (
            0 <= row < ROWS
            and 0 <= col < COLS
        )

    def is_free(self, position):

        if not self.is_valid(position):
            return False

        row, col = position

        return self.grid[row, col] == 0

    def display_info(self):

        print("\n========== WAREHOUSE MAP ==========")
        print(f"Grid dimensions : {ROWS} x {COLS}")
        print(f"Total cells     : {ROWS * COLS}")
        print(f"Cell resolution : {CELL_SIZE} m")
        print(f"Physical size   : {ROWS * CELL_SIZE} x "
              f"{COLS * CELL_SIZE} m")
        print(f"Number of racks : {len(self.racks)}")

        for rack in self.racks:
            print(f"  - {rack}")

        print("===================================\n")


# ==========================================================
# 3. A* PATH PLANNING
# ==========================================================

class AStarPlanner:

    # Eight possible movement directions
    DIRECTIONS = [
        (-1, 0),    # Up
        (1, 0),     # Down
        (0, -1),    # Left
        (0, 1),     # Right
        (-1, -1),   # Up-left
        (-1, 1),    # Up-right
        (1, -1),    # Down-left
        (1, 1)      # Down-right
    ]

    def __init__(self, warehouse):

        self.warehouse = warehouse

    def heuristic(self, current, goal):

        dx = abs(current[0] - goal[0])
        dy = abs(current[1] - goal[1])

        # Octile distance for 8-connected movement
        return (
            max(dx, dy)
            + (math.sqrt(2) - 1) * min(dx, dy)
        )

    def get_neighbors(self, position, blocked_cells):

        row, col = position

        neighbors = []

        for dr, dc in self.DIRECTIONS:

            new_position = (row + dr, col + dc)

            if not self.warehouse.is_free(new_position):
                continue

            if new_position in blocked_cells:
                continue

            # Prevent diagonal corner-cutting
            if dr != 0 and dc != 0:

                side_a = (row + dr, col)
                side_b = (row, col + dc)

                if (
                    not self.warehouse.is_free(side_a)
                    or not self.warehouse.is_free(side_b)
                    or side_a in blocked_cells
                    or side_b in blocked_cells
                ):
                    continue

            neighbors.append(new_position)

        return neighbors

    def reconstruct_path(self, came_from, current):

        path = [current]

        while current in came_from:

            current = came_from[current]
            path.append(current)

        path.reverse()

        return path

    def plan(self, start, goal, blocked_cells=None):

        if blocked_cells is None:
            blocked_cells = set()

        else:
            blocked_cells = set(blocked_cells)

        if not self.warehouse.is_free(start):
            raise ValueError(f"Start cell is blocked: {start}")

        if not self.warehouse.is_free(goal):
            raise ValueError(f"Goal cell is blocked: {goal}")

        if start in blocked_cells or goal in blocked_cells:
            raise ValueError("Start or goal is dynamically blocked")

        open_list = []

        heapq.heappush(
            open_list,
            (self.heuristic(start, goal), 0, start)
        )

        came_from = {}

        g_score = {
            start: 0
        }

        closed_set = set()

        while open_list:

            _, current_cost, current = heapq.heappop(
                open_list
            )

            if current in closed_set:
                continue

            if current_cost != g_score.get(current):
                continue

            if current == goal:

                return self.reconstruct_path(
                    came_from,
                    current
                )

            closed_set.add(current)

            for neighbor in self.get_neighbors(
                current,
                blocked_cells
            ):

                dr = abs(current[0] - neighbor[0])
                dc = abs(current[1] - neighbor[1])

                movement_cost = (
                    math.sqrt(2)
                    if dr == 1 and dc == 1
                    else 1.0
                )

                tentative_g = (
                    g_score[current] + movement_cost
                )

                if tentative_g < g_score.get(
                    neighbor, float("inf")
                ):

                    came_from[neighbor] = current

                    g_score[neighbor] = tentative_g

                    f_score = (
                        tentative_g
                        + self.heuristic(neighbor, goal)
                    )

                    heapq.heappush(
                        open_list,
                        (f_score, tentative_g, neighbor)
                    )

        return []


# ==========================================================
# 4. LIDAR SIMULATOR
# ==========================================================

class LiDARSimulator:

    def __init__(
        self,
        warehouse,
        max_range=LIDAR_MAX_RANGE,
        step=LIDAR_STEP
    ):

        self.warehouse = warehouse
        self.max_range = max_range
        self.step = step

        self.angles = np.arange(-180, 180, 1)

    def get_world_position(self, position):

        row, col = position

        x = (col + 0.5) * CELL_SIZE
        y = (row + 0.5) * CELL_SIZE

        return x, y

    def scan(
    self,
    robot_position,
    dynamic_obstacles=None,
    heading_deg=0.0
):

        if dynamic_obstacles is None:
            dynamic_obstacles = {}

        x, y = self.get_world_position(robot_position)

        distances = []

        for angle in self.angles:

            radians = math.radians(angle + heading_deg)

            distance = self.max_range

            d = self.step

            while d <= self.max_range:

                sample_x = x + d * math.cos(radians)
                sample_y = y + d * math.sin(radians)

                # Convert world position into grid cell
                col = int(sample_x / CELL_SIZE)
                row = int(sample_y / CELL_SIZE)

                # Check warehouse boundary
                if not self.warehouse.is_valid((row, col)):

                    distance = d
                    break

                # Check static obstacles
                if not self.warehouse.is_free((row, col)):

                    distance = d
                    break

                # Check dynamic circular obstacles
                hit_dynamic = False

                for obstacle_position, radius in (
                    dynamic_obstacles.items()
                ):

                    ox, oy = self.get_world_position(
                        obstacle_position
                    )

                    obstacle_distance = math.hypot(
                        sample_x - ox,
                        sample_y - oy
                    )

                    if obstacle_distance <= radius:

                        distance = d
                        hit_dynamic = True
                        break

                if hit_dynamic:
                    break

                d += self.step

            distances.append(distance)

        return np.array(distances, dtype=float)


# ==========================================================
# 5. FIVE-SECTOR OBSTACLE DETECTION
# ==========================================================

class ObstacleAvoidance:

    SECTORS = {
        "front": (-36, 36),
        "front_left": (36, 108),
        "rear_left": (108, 180),
        "rear_right": (-180, -108),
        "front_right": (-108, -36)
    }

    def __init__(self, safe_distance=D_SAFE):

        self.safe_distance = safe_distance

    def analyze(self, angles, distances):

        sector_distances = {}

        for name, (low, high) in self.SECTORS.items():

            mask = (angles >= low) & (angles < high)

            if np.any(mask):

                sector_distances[name] = float(
                    np.min(distances[mask])
                )

        return sector_distances

    def decide(self, sector_distances):

        front = sector_distances["front"]
        front_left = sector_distances["front_left"]
        front_right = sector_distances["front_right"]

        print("\n========== LIDAR SECTOR DATA ==========")

        for name, distance in sector_distances.items():

            print(f"{name:12s}: {distance:.2f} m")

        print("=======================================\n")

        # No obstacle in the forward-facing sectors
        if min(front, front_left, front_right) >= self.safe_distance:

            return "MOVE_FORWARD"

        # Obstacle on the right: steer left
        if front_right < self.safe_distance:

            return "TURN_LEFT"

        # Obstacle on the left: steer right
        if front_left < self.safe_distance:

            return "TURN_RIGHT"

        # Obstacle directly in front:
        # Choose the side with more available clearance.
        if front < self.safe_distance:

            if front_left >= front_right:
                return "TURN_LEFT"

            return "TURN_RIGHT"

        return "STOP_AND_REPLAN"


# ==========================================================
# 6. PATH COST AND VALIDATION
# ==========================================================

def calculate_path_cost(path):

    if len(path) < 2:
        return 0.0

    cost = 0.0

    for i in range(1, len(path)):

        dr = abs(path[i][0] - path[i - 1][0])
        dc = abs(path[i][1] - path[i - 1][1])

        if dr == 1 and dc == 1:
            cost += math.sqrt(2)

        else:
            cost += 1.0

    return cost


def validate_path(warehouse, path, start, goal, blocked_cells=None):

    if not path:
        return False

    blocked_cells = set(blocked_cells or [])

    if path[0] != start or path[-1] != goal:
        return False

    for cell in path:

        if not warehouse.is_free(cell):
            return False

        if cell in blocked_cells:
            return False

    # Validate every transition
    planner = AStarPlanner(warehouse)

    for i in range(1, len(path)):

        if path[i] not in planner.get_neighbors(
            path[i - 1],
            blocked_cells
        ):
            return False

    return True


# ==========================================================
# 7. WAREHOUSE VISUALIZATION
# ==========================================================

def plot_warehouse(
    warehouse,
    original_path,
    new_path,
    dynamic_obstacle,
    start,
    goal
):

    fig, ax = plt.subplots(figsize=(11, 9))

    ax.imshow(
        warehouse.grid,
        cmap="Greys",
        origin="upper",
        vmin=0,
        vmax=1
    )

    # Original path
    if original_path:

        old_rows = [p[0] for p in original_path]
        old_cols = [p[1] for p in original_path]

        ax.plot(
            old_cols,
            old_rows,
            "--",
            color="royalblue",
            linewidth=2,
            label="Original A* Path"
        )

    # Replanned path
    if new_path:

        new_rows = [p[0] for p in new_path]
        new_cols = [p[1] for p in new_path]

        ax.plot(
            new_cols,
            new_rows,
            "-",
            color="limegreen",
            linewidth=2.5,
            label="Replanned Path"
        )

    # Start
    ax.scatter(
        start[1],
        start[0],
        color="blue",
        marker="s",
        s=150,
        label="Charging Dock"
    )

    # Target
    ax.scatter(
        goal[1],
        goal[0],
        color="orange",
        marker="*",
        s=250,
        label="Target Rack"
    )

    # Dynamic obstacle
    ax.scatter(
        dynamic_obstacle[1],
        dynamic_obstacle[0],
        color="red",
        marker="X",
        s=180,
        label="Dynamic Obstacle"
    )

    ax.set_title(
        "Autonomous Warehouse Robot - A* and Obstacle Avoidance"
    )

    ax.set_xlabel("Warehouse Columns")
    ax.set_ylabel("Warehouse Rows")

    ax.set_xticks(range(COLS))
    ax.set_yticks(range(ROWS))

    ax.set_xticks(
        np.arange(-0.5, COLS, 1),
        minor=True
    )

    ax.set_yticks(
        np.arange(-0.5, ROWS, 1),
        minor=True
    )

    ax.grid(
        which="minor",
        color="gray",
        linewidth=0.5
    )

    ax.legend(loc="upper right")

    plt.tight_layout()
    plt.show()


# ==========================================================
# 8. PHASE 2 INTEGRATION TEST
# ==========================================================

def run_phase2():

    print("\n")
    print("=" * 55)
    print(" AUTONOMOUS WAREHOUSE ROBOT - PHASE 2")
    print(" A* PATH PLANNING + 360 DEGREE LIDAR")
    print("=" * 55)

    # Create warehouse
    warehouse = WarehouseMap()

    warehouse.display_info()

    # Create A* planner
    planner = AStarPlanner(warehouse)

    # Initial route
    original_path = planner.plan(
        START,
        TARGET
    )

    if not original_path:
        raise RuntimeError("No initial path found!")

    original_cost = calculate_path_cost(original_path)

    print("========== INITIAL A* PATH ==========")
    print(f"Start       : {START}")
    print(f"Destination : {TARGET}")
    print(f"Path cells  : {len(original_path)}")
    print(f"Path cost   : {original_cost:.3f}")
    print("=====================================\n")

    assert validate_path(
        warehouse,
        original_path,
        START,
        TARGET
    )

    # Select the first path cell as the moving obstacle.
    # This places it directly in the robot's intended route.
    dynamic_cell = original_path[len(original_path) // 2]

    # Circular obstacle radius in metres
    dynamic_radius = 0.20

    dynamic_obstacles = {
        dynamic_cell: dynamic_radius
    }

    print("DYNAMIC OBSTACLE DETECTED!")
    print(f"Obstacle grid position: {dynamic_cell}")

    # LiDAR scan from robot's starting position
    lidar = LiDARSimulator(warehouse)

    first_dr = original_path[1][0] - START[0]
    first_dc = original_path[1][1] - START[1]

    heading_deg = math.degrees(
        math.atan2(first_dr, first_dc)
    )

    distances = lidar.scan(
        START,
        dynamic_obstacles,
        heading_deg=heading_deg
    )

    # Analyze five sectors
    avoidance = ObstacleAvoidance()

    sectors = avoidance.analyze(
        lidar.angles,
        distances
    )

    # Decide avoidance action
    action = avoidance.decide(sectors)

    print(f"Local avoidance action: {action}")

    # Replan with dynamic obstacle marked as blocked
    blocked_cells = {dynamic_cell}

    new_path = planner.plan(
        START,
        TARGET,
        blocked_cells=blocked_cells
    )

    if not new_path:
        raise RuntimeError("Replanning failed!")

    new_cost = calculate_path_cost(new_path)

    # Verify replanned path
    valid = validate_path(
        warehouse,
        new_path,
        START,
        TARGET,
        blocked_cells
    )

    assert valid, "Replanned path contains a collision!"

    assert dynamic_cell not in new_path

    print("\n========== REPLANNING RESULTS ==========")
    print(f"Original path cost : {original_cost:.3f}")
    print(f"New path cost      : {new_cost:.3f}")
    print(f"Original cells     : {len(original_path)}")
    print(f"New path cells     : {len(new_path)}")
    print(f"Dynamic obstacle   : {dynamic_cell}")
    print(f"Collision check    : {'PASSED' if valid else 'FAILED'}")
    print("========================================\n")

    # Display warehouse
    plot_warehouse(
        warehouse,
        original_path,
        new_path,
        dynamic_cell,
        START,
        TARGET
    )

    print("PHASE 2 EXECUTION COMPLETED SUCCESSFULLY!")

    print("\n========== PATH COMPARISON ==========")

    print("Original Path:")
    print(original_path)

    print("\nReplanned Path:")
    print(new_path)

    print("\nBlocked Cell:")
    print(dynamic_cell)

    print("=====================================")
# ==========================================================
# 9. MAIN
# ==========================================================

if __name__ == "__main__":

    run_phase2()

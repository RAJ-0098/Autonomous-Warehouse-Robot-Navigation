
"""
AUTONOMOUS WAREHOUSE ROBOT PROGRAM
PHASE 4: COMPLETE INTEGRATED DEMONSTRATION

Integrates:
1. Differential-drive kinematics and PID
2. Warehouse mapping and A* path planning
3. Simulated 360-degree LiDAR
4. OpenCV SKU recognition
5. Decision Tree classification
6. Four-state pick-and-place FSM
7. Live Matplotlib animation

Execution:
python -m warehouse_robot.main_demo
"""

import math
import numpy as np
import matplotlib.pyplot as plt

from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle, Rectangle

# Phase 1 imports
from warehouse_robot.kinematics import (
    CONFIG,
    Odometry,
    inverse_kinematics,
    PIDController
)

# Phase 2 imports
from warehouse_robot.planner import (
    WarehouseMap,
    AStarPlanner,
    LiDARSimulator,
    ObstacleAvoidance,
    calculate_path_cost,
    validate_path,
    START,
    TARGET,
    DISPATCH,
    CELL_SIZE,
    D_SAFE
)

# Phase 3 imports
from warehouse_robot.vision_classifier import (
    generate_camera_frame,
    train_classifier,
    detect_packages
)


# ==========================================================
# 1. SIMULATION CONFIGURATION
# ==========================================================

DT = 0.05

ANIMATION_INTERVAL = 30

MAX_LINEAR_SPEED = 0.45

MOTOR_TIME_CONSTANT = 0.18

PICK_DURATION = 30

PLACE_DURATION = 30

DYNAMIC_OBSTACLE_RADIUS = 0.20

DYNAMIC_TRIGGER_DISTANCE = 1.0


# ==========================================================
# 2. FINITE STATE MACHINE
# ==========================================================

class RobotState:

    NAVIGATE_TO_PICK = "NAVIGATE_TO_PICK"

    PICK = "PICK"

    NAVIGATE_TO_DISPATCH = "NAVIGATE_TO_DISPATCH"

    PLACE = "PLACE"

    COMPLETE = "COMPLETE"


# ==========================================================
# 3. WAREHOUSE ROBOT
# ==========================================================

class WarehouseRobot:

    def __init__(self, warehouse, planner):

        self.warehouse = warehouse
        self.planner = planner

        # --------------------------------------------------
        # Robot initial position
        # --------------------------------------------------

        self.x = (START[1] + 0.5) * CELL_SIZE
        self.y = (START[0] + 0.5) * CELL_SIZE

        # Calculate initial heading
        initial_path = self.planner.plan(
            START,
            TARGET
        )

        dr = initial_path[1][0] - START[0]
        dc = initial_path[1][1] - START[1]

        initial_heading = math.atan2(dr, dc)

        self.odometry = Odometry(
            self.x,
            self.y,
            initial_heading
        )

        # --------------------------------------------------
        # Wheel velocity states
        # --------------------------------------------------

        self.left_speed = 0.0
        self.right_speed = 0.0

        self.left_pid = PIDController(
            CONFIG.kp,
            CONFIG.ki,
            CONFIG.kd,
            output_limit=40.0
        )

        self.right_pid = PIDController(
            CONFIG.kp,
            CONFIG.ki,
            CONFIG.kd,
            output_limit=40.0
        )

        # --------------------------------------------------
        # Navigation
        # --------------------------------------------------

        self.current_path = initial_path

        self.waypoint_index = 1

        self.goal = TARGET

        self.blocked_cells = set()

        self.original_path = initial_path.copy()

        self.replanned = False

        # --------------------------------------------------
        # Dynamic obstacle
        # --------------------------------------------------

        self.dynamic_cell = initial_path[
            len(initial_path) // 2
        ]

        self.dynamic_obstacles = {
            self.dynamic_cell: DYNAMIC_OBSTACLE_RADIUS
        }

        self.obstacle_detected = False

        self.avoidance_action = "NONE"

        self.lidar = LiDARSimulator(
            warehouse,
            max_range=5.0,
            step=0.05
        )

        self.avoidance = ObstacleAvoidance(
            safe_distance=D_SAFE
        )

        self.last_sectors = {}

        # --------------------------------------------------
        # FSM
        # --------------------------------------------------

        self.state = RobotState.NAVIGATE_TO_PICK

        self.state_timer = 0

        # --------------------------------------------------
        # Vision
        # --------------------------------------------------

        self.model = None

        self.package_results = []

        self.selected_package = None

        self.carried_package = None

        # --------------------------------------------------
        # Telemetry
        # --------------------------------------------------

        self.frame_count = 0

        self.total_distance = 0.0

        self.last_x = self.x
        self.last_y = self.y

        self.pick_completed = False
        self.delivery_completed = False

        self.event_log = []

        self.completed = False

    # ======================================================
    # COORDINATE CONVERSION
    # ======================================================

    @staticmethod
    def grid_to_world(cell):

        row, col = cell

        x = (col + 0.5) * CELL_SIZE
        y = (row + 0.5) * CELL_SIZE

        return x, y

    def get_grid_position(self):

        col = int(self.odometry.x / CELL_SIZE)
        row = int(self.odometry.y / CELL_SIZE)

        row = np.clip(row, 0, 19)
        col = np.clip(col, 0, 15)

        return int(row), int(col)

    # ======================================================
    # EVENT LOGGING
    # ======================================================

    def log_event(self, message):

        print(f"[ROBOT EVENT] {message}")

        self.event_log.append(message)

    # ======================================================
    # LIDAR SCANNING
    # ======================================================

    def perform_lidar_scan(self):

        robot_cell = self.get_grid_position()

        heading_deg = math.degrees(
            self.odometry.theta
        )

        distances = self.lidar.scan(
            robot_cell,
            self.dynamic_obstacles,
            heading_deg=heading_deg
        )

        sectors = self.avoidance.analyze(
            self.lidar.angles,
            distances
        )

        self.last_sectors = sectors

        return sectors

    # ======================================================
    # DYNAMIC OBSTACLE DETECTION
    # ======================================================

    def check_dynamic_obstacle(self, sectors):

        if self.obstacle_detected:
            return

        robot_cell = self.get_grid_position()

        dr = (
            self.dynamic_cell[0] - robot_cell[0]
        )

        dc = (
            self.dynamic_cell[1] - robot_cell[1]
        )

        grid_distance = math.hypot(
            dr * CELL_SIZE,
            dc * CELL_SIZE
        )

        front_distance = min(
            sectors["front"],
            sectors["front_left"],
            sectors["front_right"]
        )

        # Confirm that the obstacle is approaching
        if (
            grid_distance <= DYNAMIC_TRIGGER_DISTANCE
            and front_distance <= 1.2
        ):

            self.obstacle_detected = True

            self.log_event(
                f"Dynamic obstacle detected at "
                f"{self.dynamic_cell}"
            )

            self.avoidance_action = (
                self.avoidance.decide(sectors)
            )

            self.log_event(
                f"Local avoidance: {self.avoidance_action}"
            )

            # Mark dynamic obstacle as blocked
            self.blocked_cells.add(
                self.dynamic_cell
            )

            # Calculate current position
            current_cell = robot_cell

            # Recalculate global route
            new_path = self.planner.plan(
                current_cell,
                self.goal,
                self.blocked_cells
            )

            if not new_path:

                raise RuntimeError(
                    "A* failed to find an alternative path"
                )

            valid = validate_path(
                self.warehouse,
                new_path,
                current_cell,
                self.goal,
                self.blocked_cells
            )

            if not valid:

                raise RuntimeError(
                    "Replanned route contains a collision"
                )

            self.current_path = new_path

            self.waypoint_index = 1

            self.replanned = True

            self.log_event(
                f"Alternative route generated: "
                f"{len(new_path)} cells"
            )

    # ======================================================
    # WHEEL PID CONTROL + ODOMETRY
    # ======================================================

    def update_motor_control(
        self,
        target_left,
        target_right
    ):

        # PID outputs are treated as wheel acceleration
        # commands in this simulation.

        left_acceleration = self.left_pid.update(
            target_left,
            self.left_speed,
            DT
        )

        right_acceleration = self.right_pid.update(
            target_right,
            self.right_speed,
            DT
        )

        # First-order motor response
        # Uses the PID acceleration command to move
        # the actual speed toward its target.

        self.left_speed += (
            (target_left - self.left_speed)
            / MOTOR_TIME_CONSTANT
            + left_acceleration * 0.15
        ) * DT

        self.right_speed += (
            (target_right - self.right_speed)
            / MOTOR_TIME_CONSTANT
            + right_acceleration * 0.15
        ) * DT

        # Prevent unrealistic wheel speeds
        self.left_speed = float(
            np.clip(self.left_speed, -10, 10)
        )

        self.right_speed = float(
            np.clip(self.right_speed, -10, 10)
        )

        # Update robot pose using midpoint odometry
        self.odometry.update(
            self.left_speed,
            self.right_speed,
            DT
        )

        self.x = self.odometry.x
        self.y = self.odometry.y

        distance = math.hypot(
            self.x - self.last_x,
            self.y - self.last_y
        )

        self.total_distance += distance

        self.last_x = self.x
        self.last_y = self.y

    # ======================================================
    # PATH FOLLOWING
    # ======================================================

    def follow_path(self):

        if not self.current_path:
            return False

        # Get current waypoint
        waypoint = self.current_path[
            self.waypoint_index
        ]

        target_x, target_y = self.grid_to_world(
            waypoint
        )

        dx = target_x - self.x
        dy = target_y - self.y

        distance = math.hypot(dx, dy)

        # Move to next waypoint when close enough
        if distance < 0.12:

            if (
                self.waypoint_index
                < len(self.current_path) - 1
            ):

                self.waypoint_index += 1

                return False

            else:

                return True

        # Desired robot orientation
        desired_heading = math.atan2(dy, dx)

        heading_error = (
            desired_heading - self.odometry.theta
            + math.pi
        ) % (2 * math.pi) - math.pi

        # Angular velocity command
        angular_velocity = float(
            np.clip(
                2.5 * heading_error,
                -1.5,
                1.5
            )
        )

        # Linear velocity command
        linear_velocity = min(
            MAX_LINEAR_SPEED,
            distance * 0.9
        )

        # Reduce forward movement when turning sharply
        linear_velocity *= max(
            0.0,
            math.cos(heading_error)
        )

        # Convert robot velocity into wheel speeds
        target_left, target_right = (
            inverse_kinematics(
                linear_velocity,
                angular_velocity
            )
        )

        # Update wheel controller and odometry
        self.update_motor_control(
            target_left,
            target_right
        )

        return False

    # ======================================================
    # START NAVIGATION TO A NEW GOAL
    # ======================================================

    def set_navigation_goal(self, goal):

        current_cell = self.get_grid_position()

        new_path = self.planner.plan(
            current_cell,
            goal,
            self.blocked_cells
        )

        if not new_path:

            raise RuntimeError(
                f"No route found to {goal}"
            )

        self.goal = goal

        self.current_path = new_path

        self.waypoint_index = 1

        # Reset PID memory for the new leg
        self.left_pid.reset()
        self.right_pid.reset()

        self.log_event(
            f"New destination: {goal}"
        )

        self.log_event(
            f"Route generated: {len(new_path)} cells"
        )

    # ======================================================
    # SKU RECOGNITION
    # ======================================================

    def recognize_packages(self):

        self.log_event(
            "Activating warehouse camera..."
        )

        frame = generate_camera_frame()

        self.package_results, _ = detect_packages(
            frame,
            self.model
        )

        if not self.package_results:

            raise RuntimeError(
                "No SKU packages detected"
            )

        self.log_event(
            f"Detected {len(self.package_results)} packages"
        )

        for item in self.package_results:

            self.log_event(
                f"{item['color'].upper()} -> "
                f"{item['class']}"
            )

        # Select the first package: Fragile Box
        self.selected_package = next(
            (
                item for item in self.package_results
                if item["class"] == "Fragile Box"
            ),
            self.package_results[0]
        )

        self.log_event(
            f"Selected SKU: "
            f"{self.selected_package['class']}"
        )

    # ======================================================
    # FOUR-STATE FINITE STATE MACHINE
    # ======================================================

    def update_fsm(self):

        self.frame_count += 1

        # --------------------------------------------------
        # STATE 1: NAVIGATE TO PICK
        # --------------------------------------------------

        if self.state == RobotState.NAVIGATE_TO_PICK:

            # Scan periodically
            if self.frame_count % 5 == 0:

                sectors = self.perform_lidar_scan()

                self.check_dynamic_obstacle(
                    sectors
                )

            reached = self.follow_path()

            if reached:

                self.left_speed = 0.0
                self.right_speed = 0.0

                self.recognize_packages()

                self.state = RobotState.PICK

                self.state_timer = 0

                self.log_event(
                    "STATE CHANGE: NAVIGATE_TO_PICK -> PICK"
                )

        # --------------------------------------------------
        # STATE 2: PICK
        # --------------------------------------------------

        elif self.state == RobotState.PICK:

            self.state_timer += 1

            if self.state_timer == 1:

                self.log_event(
                    "Manipulator extending towards package..."
                )

            if self.state_timer >= PICK_DURATION:

                self.carried_package = (
                    self.selected_package["class"]
                )

                self.pick_completed = True

                self.log_event(
                    f"Gripper closed. Picked: "
                    f"{self.carried_package}"
                )

                self.state = (
                    RobotState.NAVIGATE_TO_DISPATCH
                )

                self.state_timer = 0

                self.set_navigation_goal(
                    DISPATCH
                )

                self.log_event(
                    "STATE CHANGE: PICK -> "
                    "NAVIGATE_TO_DISPATCH"
                )

        # --------------------------------------------------
        # STATE 3: NAVIGATE TO DISPATCH
        # --------------------------------------------------

        elif (
            self.state
            == RobotState.NAVIGATE_TO_DISPATCH
        ):

            reached = self.follow_path()

            if reached:

                self.left_speed = 0.0
                self.right_speed = 0.0

                self.state = RobotState.PLACE

                self.state_timer = 0

                self.log_event(
                    "STATE CHANGE: "
                    "NAVIGATE_TO_DISPATCH -> PLACE"
                )

        # --------------------------------------------------
        # STATE 4: PLACE
        # --------------------------------------------------

        elif self.state == RobotState.PLACE:

            self.state_timer += 1

            if self.state_timer == 1:

                self.log_event(
                    "Opening gripper at dispatch bay..."
                )

            if self.state_timer >= PLACE_DURATION:

                self.delivery_completed = True

                self.carried_package = None

                self.state = RobotState.COMPLETE

                self.completed = True

                self.log_event(
                    "Package successfully delivered!"
                )

                self.log_event(
                    "WAREHOUSE MISSION COMPLETED!"
                )


# ==========================================================
# 4. LIVE WAREHOUSE ANIMATION
# ==========================================================

class WarehouseSimulation:

    def __init__(self):

        print("\n")
        print("=" * 60)
        print(" AUTONOMOUS WAREHOUSE ROBOT")
        print(" PHASE 4: COMPLETE LIVE SIMULATION")
        print("=" * 60)

        # Create warehouse
        self.warehouse = WarehouseMap()

        # Create A* planner
        self.planner = AStarPlanner(
            self.warehouse
        )

        # Train SKU classifier
        print("\nTraining SKU Decision Tree...")

        (
            self.model,
            self.confusion_matrix,
            self.accuracy,
            self.macro_f1
        ) = train_classifier()

        # Create robot
        self.robot = WarehouseRobot(
            self.warehouse,
            self.planner
        )

        self.robot.model = self.model

        print("\nRobot initialized successfully!")

        print(f"Charging dock : {START}")
        print(f"Target rack    : {TARGET}")
        print(f"Dispatch bay   : {DISPATCH}")

        print(
            f"Dynamic obstacle: "
            f"{self.robot.dynamic_cell}"
        )

        print("\nStarting live warehouse simulation...\n")

        # --------------------------------------------------
        # Plot setup
        # --------------------------------------------------

        self.fig, self.ax = plt.subplots(
            figsize=(12, 9)
        )

        self.ax.imshow(
            self.warehouse.grid,
            cmap="Greys",
            origin="upper",
            vmin=0,
            vmax=1
        )

        self.ax.set_xlim(-0.5, 15.5)
        self.ax.set_ylim(19.5, -0.5)

        self.ax.set_xticks(range(16))
        self.ax.set_yticks(range(20))

        self.ax.set_xticks(
            np.arange(-0.5, 16, 1),
            minor=True
        )

        self.ax.set_yticks(
            np.arange(-0.5, 20, 1),
            minor=True
        )

        self.ax.grid(
            which="minor",
            color="gray",
            linewidth=0.5
        )

        self.ax.set_title(
            "Autonomous Warehouse Robot - Live Simulation",
            fontsize=15
        )

        self.ax.set_xlabel("Warehouse Columns")
        self.ax.set_ylabel("Warehouse Rows")

        # Warehouse rack labels
        rack_labels = {
            "A1": (4, 3.5),
            "A2": (4, 8.5),
            "A3": (4, 13.5),
            "B1": (11, 3.5),
            "B2": (11, 8.5),
            "B3": (11, 13.5)
        }

        for rack_name, (x, y) in rack_labels.items():
            self.ax.text(
                x, y,
                rack_name,
                color="white",
                fontsize=9,
                fontweight="bold",
                ha="center",
                va="center",
                bbox=dict(
                    facecolor="black",
                    alpha=0.65,
                    edgecolor="white",
                    boxstyle="round,pad=0.3"
                ),
                zorder=8
            )


        # --------------------------------------------------
        # Static markers
        # --------------------------------------------------

        self.ax.scatter(
            START[1],
            START[0],
            color="blue",
            marker="s",
            s=160,
            label="Charging Dock",
            zorder=5
        )

        self.ax.scatter(
            TARGET[1],
            TARGET[0],
            color="orange",
            marker="*",
            s=250,
            label="Target Rack",
            zorder=5
        )

        self.ax.scatter(
            DISPATCH[1],
            DISPATCH[0],
            color="purple",
            marker="D",
            s=120,
            label="Dispatch Bay",
            zorder=5
        )

        # Dynamic obstacle
        self.obstacle_marker = self.ax.scatter(
            self.robot.dynamic_cell[1],
            self.robot.dynamic_cell[0],
            color="red",
            marker="X",
            s=180,
            label="Dynamic Obstacle",
            zorder=7
        )

        # --------------------------------------------------
        # Robot graphics
        # --------------------------------------------------

        self.robot_marker = self.ax.scatter(
            [],
            [],
            color="lime",
            edgecolors="black",
            s=220,
            label="Robot",
            zorder=10
        )

        # Robot heading
        self.heading_line, = self.ax.plot(
            [],
            [],
            color="red",
            linewidth=2.5,
            zorder=11
        )

        # Simulated manipulator
        self.arm_line, = self.ax.plot(
            [],
            [],
            color="darkorange",
            linewidth=4,
            marker="o",
            markersize=5,
            zorder=12
        )

        # Carried package marker
        self.package_marker = self.ax.scatter(
            [],
            [],
            color="yellow",
            edgecolors="black",
            marker="s",
            s=100,
            zorder=13
        )

        # --------------------------------------------------
        # Planned route
        # --------------------------------------------------

        # Original A* route (preserved for comparison)
        original_rows = [
            cell[0] for cell in self.robot.original_path
        ]

        original_cols = [
            cell[1] for cell in self.robot.original_path
        ]


        self.original_path_line, = self.ax.plot(
            original_cols,
            original_rows,
            color="deepskyblue",
            linestyle=":",
            linewidth=3.5,
            label="Original A* Route",
            zorder=3
        )



        self.path_line, = self.ax.plot(
            [],
            [],
            color="limegreen",
            linewidth=2.5,
            label="Replanned Active Route",
            zorder=4
        )


        # --------------------------------------------------
        # Telemetry panel
        # --------------------------------------------------

        self.telemetry = self.ax.text(
            0.02,
            0.98,
            "",
            transform=self.ax.transAxes,
            verticalalignment="top",
            fontsize=9,
            family="monospace",
            bbox=dict(
                facecolor="white",
                alpha=0.9,
                edgecolor="gray"
            ),
            zorder=20
        )

        self.ax.legend(
            loc="lower left",
            fontsize=8
        )

        self.animation_holder = {}
        self.metrics_printed = False

    # ======================================================
    # UPDATE GRAPHICS
    # ======================================================

    def update_visuals(self):

        robot = self.robot

        # Convert world coordinates to grid plot coordinates
        plot_x = robot.x / CELL_SIZE - 0.5
        plot_y = robot.y / CELL_SIZE - 0.5

        self.robot_marker.set_offsets([
            [plot_x, plot_y]
        ])

        # Heading indicator
        heading_length = 0.7

        hx = plot_x + heading_length * math.cos(
            robot.odometry.theta
        )

        hy = plot_y + heading_length * math.sin(
            robot.odometry.theta
        )

        self.heading_line.set_data(
            [plot_x, hx],
            [plot_y, hy]
        )

        # --------------------------------------------------
        # Three-segment simulated manipulator
        # --------------------------------------------------

        arm_length = 0.65

        arm_x = [
            plot_x,
            plot_x + arm_length * math.cos(
                robot.odometry.theta
            ),
            plot_x + 1.3 * arm_length * math.cos(
                robot.odometry.theta
            )
        ]

        arm_y = [
            plot_y,
            plot_y + arm_length * math.sin(
                robot.odometry.theta
            ),
            plot_y + 1.3 * arm_length * math.sin(
                robot.odometry.theta
            )
        ]

        if robot.state == RobotState.PICK:

            extension = min(
                robot.state_timer / PICK_DURATION,
                1.0
            )

            arm_x[2] = (
                arm_x[1]
                + extension * 0.35
                * math.cos(robot.odometry.theta)
            )

            arm_y[2] = (
                arm_y[1]
                + extension * 0.35
                * math.sin(robot.odometry.theta)
            )

        self.arm_line.set_data(
            arm_x,
            arm_y
        )

        # Package carried by the robot
        if robot.carried_package is not None:

            self.package_marker.set_offsets([
                [arm_x[2], arm_y[2]]
            ])

        else:

            self.package_marker.set_offsets(
                np.empty((0, 2))
            )

        # --------------------------------------------------
        # Active path
        # --------------------------------------------------

        if robot.current_path:

            rows = [
                cell[0]
                for cell in robot.current_path
            ]

            cols = [
                cell[1]
                for cell in robot.current_path
            ]

            self.path_line.set_data(
                cols,
                rows
            )

        # --------------------------------------------------
        # Telemetry
        # --------------------------------------------------

        sectors = robot.last_sectors

        front_distance = sectors.get(
            "front",
            0.0
        )

        # Mission progress
        progress = {
            RobotState.NAVIGATE_TO_PICK: 25,
            RobotState.PICK: 50,
            RobotState.NAVIGATE_TO_DISPATCH: 75,
            RobotState.PLACE: 90,
            RobotState.COMPLETE: 100
        }

        telemetry_text = (
            f"=== ROBOT CONTROL DASHBOARD ===\n"
            f"STATE: {robot.state}\n"
            f"MISSION PROGRESS: {progress[robot.state]}%\n"
            f"POSITION: ({plot_y:.2f}, {plot_x:.2f})\n"
            f"HEADING: "
            f"{math.degrees(robot.odometry.theta):.1f} deg\n"
            f"LEFT WHEEL: {robot.left_speed:.2f} rad/s\n"
            f"RIGHT WHEEL: {robot.right_speed:.2f} rad/s\n"
            f"LIDAR FRONT: {front_distance:.2f} m\n"
            f"OBSTACLE: "
            f"{'DETECTED' if robot.obstacle_detected else 'CLEAR'}\n"
            f"REPLANNED: {robot.replanned}\n"
            f"SKU: "
            f"{robot.carried_package or 'NOT CARRIED'}\n"
            f"DISTANCE: {robot.total_distance:.2f} m"
        )


        self.telemetry.set_text(
            telemetry_text
        )

    # ======================================================
    # ANIMATION UPDATE
    # ======================================================


    def animate(self, frame):

        # DEBUG: Confirm animation frames are executing
        if frame % 20 == 0:
            print(
                f"Animation frame: {frame} | "
                f"Position: ({self.robot.x:.2f}, "
                f"{self.robot.y:.2f}) | "
                f"State: {self.robot.state}"
            )

        # Update robot logic
        self.robot.update_fsm()

        # Update graphical elements
        self.update_visuals()

        # Print final metrics only once
        if self.robot.completed:

            if not self.metrics_printed:

                self.metrics_printed = True

                print("\n========== FINAL ROBOT METRICS ==========")

                print(
                    f"Total travelled distance: "
                    f"{self.robot.total_distance:.2f} m"
                )

                print(
                    f"Obstacle avoidance: "
                    f"{self.robot.obstacle_detected}"
                )

                print(
                    f"Package picked: "
                    f"{self.robot.pick_completed}"
                )

                print(
                    f"Package delivered: "
                    f"{self.robot.delivery_completed}"
                )

                print(
                    f"Classifier accuracy: "
                    f"{self.accuracy * 100:.2f}%"
                )

                print("=========================================")

            # Stop animation only after mission completion
            if self.animation_holder:
                self.animation_holder["animation"].event_source.stop()


        return (
            self.robot_marker,
            self.heading_line,
            self.arm_line,
            self.package_marker,
            self.original_path_line,
            self.path_line,
            self.telemetry
        )


    # ======================================================
    # RUN SIMULATION
    # ======================================================

    def run(self):

        animation = FuncAnimation(
            self.fig,
            self.animate,
            frames=range(2500),
            interval=ANIMATION_INTERVAL,
            repeat=False,
            blit=False
        )

        self.animation_holder[
            "animation"
        ] = animation

        plt.tight_layout()

        plt.show()

        if self.robot.completed:

            print(
                "\nAUTONOMOUS WAREHOUSE MISSION "
                "COMPLETED SUCCESSFULLY!"
            )

        else:

            print(
                "\nSimulation window closed before "
                "mission completion."
            )


# ==========================================================
# 5. MAIN ENTRY POINT
# ==========================================================

def main():

    simulation = WarehouseSimulation()

    simulation.run()


if __name__ == "__main__":

    main()

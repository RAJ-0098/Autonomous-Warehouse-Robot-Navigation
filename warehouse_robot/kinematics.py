
"""
Autonomous Warehouse Robot Program
Phase 1: Differential Drive Kinematics + PID Control

Robot parameters:
    Wheel radius = 0.08 m
    Wheel base   = 0.40 m

PID:
    Kp = 2.4
    Ki = 1.1
    Kd = 0.18
"""

import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass


# ==========================================================
# 1. ROBOT CONFIGURATION
# ==========================================================

@dataclass
class RobotConfig:
    wheel_radius: float = 0.08
    wheel_base: float = 0.40

    kp: float = 2.4
    ki: float = 1.1
    kd: float = 0.18


CONFIG = RobotConfig()


# ==========================================================
# 2. INVERSE KINEMATICS
# Convert robot velocity into individual wheel velocities
# ==========================================================

def inverse_kinematics(linear_velocity, angular_velocity):
    """
    Input:
        linear_velocity  -> m/s
        angular_velocity -> rad/s

    Output:
        left_wheel_speed, right_wheel_speed -> rad/s
    """

    r = CONFIG.wheel_radius
    L = CONFIG.wheel_base

    left = (linear_velocity - (L * angular_velocity / 2)) / r
    right = (linear_velocity + (L * angular_velocity / 2)) / r

    return left, right


# ==========================================================
# 3. FORWARD KINEMATICS
# Convert wheel velocities into robot velocity
# ==========================================================

def forward_kinematics(left_wheel_speed, right_wheel_speed):
    """
    Input:
        Left and right wheel angular velocities (rad/s)

    Output:
        Linear velocity (m/s)
        Angular velocity (rad/s)
    """

    r = CONFIG.wheel_radius
    L = CONFIG.wheel_base

    linear = (r / 2) * (left_wheel_speed + right_wheel_speed)

    angular = (r / L) * (right_wheel_speed - left_wheel_speed)

    return linear, angular


# ==========================================================
# 4. MIDPOINT ODOMETRY
# Estimate robot position using wheel velocities
# ==========================================================

class Odometry:

    def __init__(self, x=0.0, y=0.0, theta=0.0):

        self.x = x
        self.y = y
        self.theta = theta

        self.history = [(x, y, theta)]

    def update(self, left_wheel_speed, right_wheel_speed, dt):
        """
        Update robot pose using midpoint integration.

        Wheel speeds: rad/s
        dt: seconds
        """

        r = CONFIG.wheel_radius
        L = CONFIG.wheel_base

        # Distance travelled by each wheel
        delta_left = r * left_wheel_speed * dt
        delta_right = r * right_wheel_speed * dt

        # Average movement
        delta_s = (delta_right + delta_left) / 2

        # Change in orientation
        delta_theta = (delta_right - delta_left) / L

        # Midpoint orientation
        midpoint_theta = self.theta + delta_theta / 2

        # Update position
        self.x += delta_s * np.cos(midpoint_theta)
        self.y += delta_s * np.sin(midpoint_theta)

        # Update orientation
        self.theta += delta_theta

        # Keep angle within [-pi, pi]
        self.theta = (self.theta + np.pi) % (2 * np.pi) - np.pi

        self.history.append((self.x, self.y, self.theta))

        return self.x, self.y, self.theta


# ==========================================================
# 5. PID VELOCITY CONTROLLER
# ==========================================================

class PIDController:

    def __init__(self, kp, ki, kd, output_limit=40.0):

        self.kp = kp
        self.ki = ki
        self.kd = kd

        self.output_limit = output_limit

        self.integral = 0.0
        self.previous_measurement = None

    def reset(self):

        self.integral = 0.0
        self.previous_measurement = None

    def update(self, setpoint, measurement, dt):
        """
        Returns the control output.

        For this simulation, output represents
        commanded wheel acceleration (rad/s^2).
        """

        if dt <= 0:
            raise ValueError("dt must be positive")

        error = setpoint - measurement

        # Derivative on measurement avoids setpoint kick
        if self.previous_measurement is None:
            derivative = 0.0
        else:
            derivative = (
                measurement - self.previous_measurement
            ) / dt

        # Candidate integral
        candidate_integral = self.integral + error * dt

        # PID output before saturation
        raw_output = (
            self.kp * error
            + self.ki * candidate_integral
            - self.kd * derivative
        )

        # Output saturation
        output = np.clip(
            raw_output,
            -self.output_limit,
            self.output_limit
        )

        # Conditional anti-windup:
        # Integrate normally unless saturation would worsen
        # the saturation in the direction of the error.
        if (
            raw_output == output
            or (raw_output > output and error < 0)
            or (raw_output < output and error > 0)
        ):
            self.integral = candidate_integral

        self.previous_measurement = measurement

        return float(output)


# ==========================================================
# 6. PID STEP-RESPONSE SIMULATION
# Simulate a wheel motor responding to a velocity command
# ==========================================================

def simulate_pid_step_response():

    dt = 0.01
    duration = 5.0

    time = np.arange(0, duration + dt, dt)

    # Desired wheel speed
    setpoint = np.zeros(len(time))

    setpoint[time >= 0.5] = 8.0

    # Simulated motor parameters
    motor_time_constant = 0.18

    actual_speed = 0.0

    pid = PIDController(
        kp=CONFIG.kp,
        ki=CONFIG.ki,
        kd=CONFIG.kd,
        output_limit=40.0
    )

    speed_history = []
    control_history = []

    # Simulate motor response
    for target in setpoint:

        control = pid.update(
            target,
            actual_speed,
            dt
        )

        # First-order motor model:
        # acceleration = (command - actual speed) / tau
        motor_acceleration = (
            control - actual_speed
        ) / motor_time_constant

        actual_speed += motor_acceleration * dt

        speed_history.append(actual_speed)
        control_history.append(control)

    speed_history = np.array(speed_history)
    control_history = np.array(control_history)

    # Calculate steady-state error
    final_error = abs(
        setpoint[-1] - speed_history[-1]
    )

    print("\n========== PID STEP RESPONSE ==========")
    print(f"Target wheel speed : {setpoint[-1]:.2f} rad/s")
    print(f"Final wheel speed  : {speed_history[-1]:.2f} rad/s")
    print(f"Steady-state error : {final_error:.4f} rad/s")
    print(f"Kp = {CONFIG.kp}")
    print(f"Ki = {CONFIG.ki}")
    print(f"Kd = {CONFIG.kd}")
    print("=======================================\n")

    # Plot results
    fig, axes = plt.subplots(2, 1, figsize=(10, 7))

    axes[0].plot(
        time,
        setpoint,
        "--",
        label="Desired Speed"
    )

    axes[0].plot(
        time,
        speed_history,
        label="Actual Speed"
    )

    axes[0].set_title("PID Wheel Velocity Step Response")
    axes[0].set_ylabel("Angular Velocity (rad/s)")
    axes[0].set_xlabel("Time (seconds)")
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(
        time,
        control_history,
        label="PID Control Output"
    )

    axes[1].set_title("PID Controller Output")
    axes[1].set_ylabel("Acceleration Command (rad/s²)")
    axes[1].set_xlabel("Time (seconds)")
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    plt.show()

    return time, setpoint, speed_history


# ==========================================================
# 7. ODOMETRY SIMULATION
# ==========================================================

def simulate_odometry():

    robot = Odometry()

    dt = 0.1

    # Robot moves forward for 5 seconds
    left, right = inverse_kinematics(0.5, 0.0)

    for _ in range(50):
        robot.update(left, right, dt)

    print("\n========== ODOMETRY TEST ==========")
    print(f"X Position : {robot.x:.3f} m")
    print(f"Y Position : {robot.y:.3f} m")
    print(f"Orientation: {np.degrees(robot.theta):.2f} degrees")
    print("===================================\n")

    return robot


# ==========================================================
# 8. RUN ALL PHASE 1 TESTS
# ==========================================================

def run_tests():

    print("\nAUTONOMOUS WAREHOUSE ROBOT")
    print("PHASE 1: KINEMATICS AND PID")
    print("-----------------------------------")

    # Test inverse kinematics
    left, right = inverse_kinematics(0.5, 0.0)

    print("\nInverse Kinematics:")
    print(f"Left wheel  : {left:.3f} rad/s")
    print(f"Right wheel : {right:.3f} rad/s")

    # Test forward kinematics
    linear, angular = forward_kinematics(left, right)

    print("\nForward Kinematics:")
    print(f"Linear velocity  : {linear:.3f} m/s")
    print(f"Angular velocity : {angular:.3f} rad/s")

    assert np.isclose(linear, 0.5)
    assert np.isclose(angular, 0.0)

    print("\nKinematics verification: PASSED")

    # Test odometry
    robot = simulate_odometry()

    assert np.isclose(robot.x, 2.5, atol=1e-6)
    assert np.isclose(robot.y, 0.0, atol=1e-6)

    print("Odometry verification: PASSED")

    # Test turning
    turn_left, turn_right = inverse_kinematics(0.0, 1.0)

    assert turn_left < 0 < turn_right

    print("Turning verification: PASSED")

    # PID response
    simulate_pid_step_response()

    print("PHASE 1 EXECUTION COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    run_tests()

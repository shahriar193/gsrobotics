# Copyright 2025 Trossen Robotics
# (license header unchanged)

# Purpose:
# This script demonstrates how to perform position control in Cartesian space.

# Hardware setup:
# 1. A WXAI V0 arm with leader end effector and ip at 192.168.1.2

import numpy as np
import trossen_arm
import time

def move_by(driver, cartesian_positions, delta, goal_time):
    """Add a 6D delta to the current pose and command a Cartesian move."""
    cartesian_positions += np.array(delta, dtype=float)
    driver.set_cartesian_positions(
        cartesian_positions,
        trossen_arm.InterpolationSpace.cartesian,
        goal_time=goal_time
    )
    return cartesian_positions

def toggle_grip(driver, close_pos=0.008, open_pos=0.013, t=0.5):
    """Close then open with blocking timing identical to original."""
    driver.set_gripper_position(close_pos, goal_time=t, blocking=True)
    time.sleep(0.5)
    driver.set_gripper_position(open_pos,  goal_time=t, blocking=True)

if __name__ == '__main__':
    # --- Init & config ---
    driver = trossen_arm.TrossenArmDriver()
    driver.configure(
        trossen_arm.Model.wxai_v0,
        trossen_arm.StandardEndEffector.wxai_v0_follower,
        "192.168.1.99",
        False
    )

    # Custom tool pose on flange (same as original)
    end_effector = driver.get_end_effector()
    end_effector.t_flange_tool[0] = 0.0
    driver.set_end_effector(end_effector)

    # --- Modes ---
    driver.set_arm_modes(trossen_arm.Mode.position)

    driver.set_arm_positions(
        np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        1.0,
        True
    )

    # --- Read current pose (for logging only) ---
    cartesian_positions = driver.get_cartesian_positions()
    print(cartesian_positions)

    # --- Move to initial joint pose ---
    print("Moving the arm...")
    driver.set_arm_modes(trossen_arm.Mode.position)
    driver.set_arm_positions(
        np.array([-np.pi/2, 0.0, 0.0, 0.0, 0.0, 0.0]),
        1.5,
        True
    )
    cartesian_positions = driver.get_cartesian_positions()

    # --- Gripper mode & initial open ---
    driver.set_gripper_mode(trossen_arm.Mode.position)
    driver.set_gripper_position(0.020, goal_time=2.0, blocking=True)

    # --- Offset to approach pose (y-, z+) ---
    cartesian_positions = move_by(driver, cartesian_positions, [0.0, -0.17, 0.02, 0.0, 0.0, 0.0], goal_time=2.0)

    # --- Repeated: close/open, descend 1 cm in z (10 times total, identical timing) ---
    for _ in range(10):
        toggle_grip(driver, close_pos=0.017, open_pos=0.020, t=0.5)
        cartesian_positions = move_by(driver, cartesian_positions, [0.0, 0.0, -0.01, 0.0, 0.0, 0.0], goal_time=2.0)

    toggle_grip(driver, close_pos=0.017, open_pos=0.020, t=0.5)

    # --- Retreat: y+, z+ then small z- (same magnitudes & timings) ---
    cartesian_positions = move_by(driver, cartesian_positions, [0.0,  0.16, 0.1, 0.0, 0.0, 0.0], goal_time=2.0)
    cartesian_positions = move_by(driver, cartesian_positions, [0.0,  0.0, -0.02, 0.0, 0.0, 0.0], goal_time=1.0)

    # --- Return joints & close gripper (same as original) ---
    driver.set_arm_positions(np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0]), 3.0, True)
    # driver.set_gripper_position(0.0, goal_time=2.0, blocking=True)

#!/usr/bin/env python3
"""Show a saved A* route and driven trajectory in Gazebo Classic (ROS Noetic).

Reads path.csv and robot.csv from an experiment_1_* result directory.
Spawns two static, collision-free visual models in the currently running Gazebo world.
"""

import argparse
import csv
import math
from pathlib import Path

import rospy
from gazebo_msgs.srv import DeleteModel, SpawnModel
from geometry_msgs.msg import Pose


ROOT = Path.home() / "catkin_ws" / "experiment_results"


def read_xy(csv_file):
    with csv_file.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        names = reader.fieldnames or []
        def column(target):
            matches = [n for n in names if n.strip().lower() == target]
            if not matches:
                matches = [n for n in names if n.strip().lower().endswith("_" + target)]
            if not matches:
                raise ValueError(f"{csv_file.name}: no '{target}' column; found {names}")
            return matches[0]
        col_x, col_y = column("x"), column("y")
        points = []
        for record in reader:
            try:
                x, y = float(record[col_x]), float(record[col_y])
                if math.isfinite(x) and math.isfinite(y):
                    points.append((x, y))
            except (TypeError, ValueError):
                continue
    if not points:
        raise ValueError(f"No valid XY points in {csv_file}")
    return points


def compact(points, min_distance=0.025, max_points=300):
    """Keep a legible trail without thousands of separate Gazebo visuals."""
    kept = [points[0]]
    for p in points[1:-1]:
        if math.hypot(p[0] - kept[-1][0], p[1] - kept[-1][1]) >= min_distance:
            kept.append(p)
    if len(points) > 1:
        kept.append(points[-1])
    if len(kept) > max_points:
        indices = [round(i * (len(kept) - 1) / (max_points - 1)) for i in range(max_points)]
        kept = [kept[i] for i in indices]
    return kept


def line_visuals(points, rgba, z, prefix):
    r, g, b = rgba
    color = f"{r} {g} {b} 1"
    visuals = []
    n = 0
    for (x1, y1), (x2, y2) in zip(points, points[1:]):
        length = math.hypot(x2 - x1, y2 - y1)
        if length < 1e-6:
            continue
        yaw = math.atan2(y2 - y1, x2 - x1)
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        visuals.append(f"""
      <visual name="{prefix}_{n}">
        <pose>{mx:.8f} {my:.8f} {z:.5f} 0 0 {yaw:.8f}</pose>
        <geometry><box><size>{length:.8f} 0.035 0.012</size></box></geometry>
        <material><ambient>{color}</ambient><diffuse>{color}</diffuse></material>
        <cast_shadows>false</cast_shadows>
      </visual>""")
        n += 1
    return "".join(visuals), n


def build_sdf(model_name, points, color, z):
    visuals, count = line_visuals(points, color, z, model_name)
    if not count:
        raise ValueError(f"{model_name}: need at least 2 distinct points")
    return f"""<?xml version="1.0"?>
<sdf version="1.6"><model name="{model_name}">
  <static>true</static>
  <link name="line">{visuals}</link>
</model></sdf>"""


def draw(model_name, points, color, z, spawn, delete):
    try:
        delete(model_name)
        rospy.sleep(0.5)
    except rospy.ServiceException:
        pass  # The old visualization might not exist.
    msg = Pose()
    msg.orientation.w = 1.0
    response = spawn(model_name, build_sdf(model_name, points, color, z), "", msg, "world")
    if not response.success:
        raise RuntimeError(f"Gazebo couldn't draw {model_name}: {response.status_message}")
    print(f"Drawn {model_name}: {len(points)} points")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, help="experiment result folder (default: latest experiment_1_*)")
    parser.add_argument("--z", type=float, default=0.055, help="Height of line center above the Gazebo world Z=0 floor, m")
    parser.add_argument("--only-plan", action="store_true", help="Draw planned route only")
    parser.add_argument("--clear", action="store_true", help="Remove earlier visualization")
    args = parser.parse_args()
    rospy.init_node("astar_gazebo_visualizer", anonymous=True)
    rospy.wait_for_service("/gazebo/delete_model", timeout=10)
    rospy.wait_for_service("/gazebo/spawn_sdf_model", timeout=10)
    delete = rospy.ServiceProxy("/gazebo/delete_model", DeleteModel)
    spawn = rospy.ServiceProxy("/gazebo/spawn_sdf_model", SpawnModel)
    names = ("astar_planned_line", "astar_actual_line")
    if args.clear:
        for name in names:
            delete(name)
        print("Visualization removed")
        return
    folder = args.run or max(ROOT.glob("experiment_1_*"), key=lambda p: p.stat().st_mtime)
    print("Experiment:", folder)
    planned = compact(read_xy(folder / "path.csv"))
    draw(names[0], planned, (0.95, 0.08, 0.08), args.z, spawn, delete)
    if not args.only_plan:
        actual = compact(read_xy(folder / "robot.csv"))
        if len(actual) > 1 and any(math.hypot(x-actual[0][0], y-actual[0][1]) > 0.01 for x, y in actual[1:]):
            draw(names[1], actual, (0.10, 0.85, 0.15), args.z + 0.013, spawn, delete)
        else:
            print("Actual trail missing or no movement: green line skipped")
    print("Red = planned A* path; green = recorded trajectory.")
    print("These are visual-only models; Gazebo collisions and robot controls are untouched.")


if __name__ == "__main__":
    main()

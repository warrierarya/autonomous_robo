#!/usr/bin/env python3
"""
Hybrid A* - CURVED ROAD WITH BOUNDARY BUFFER
- Vehicle stays AWAY from road boundaries (buffer zone)
- Wider road (7.0m)
- Avoids getting too close to edges
- Kinematics analysis
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon
from matplotlib.animation import FuncAnimation
import heapq
from dataclasses import dataclass, field
from typing import List
import time
from datetime import datetime

class Config:
    WHEELBASE = 2.5
    WIDTH = 1.0
    LENGTH = 3.0
    MAX_STEER = np.deg2rad(35)
    NUM_STEER_ACTIONS = 9
    MOTION_STEP = 0.8
    XY_RESOLUTION = 0.3
    YAW_RESOLUTION = np.deg2rad(10)
    FORWARD_COST = 1.0
    H_WEIGHT = 1.2
    SAFETY_MARGIN = 0.2
    ROAD_WIDTH = 7.0
    BOUNDARY_BUFFER = 0.8  # Keep vehicle 0.8m away from road edges

@dataclass(order=True)
class Node:
    f_cost: float
    x: float = field(compare=False)
    y: float = field(compare=False)
    yaw: float = field(compare=False)
    g_cost: float = field(compare=False)
    parent: object = field(default=None, compare=False)
    
    def __hash__(self):
        return hash((round(self.x / Config.XY_RESOLUTION),
                    round(self.y / Config.XY_RESOLUTION),
                    round(self.yaw / Config.YAW_RESOLUTION)))

@dataclass
class Path:
    x_list: List[float]
    y_list: List[float]
    yaw_list: List[float]
    cost: float = 0.0

class BicycleModel:
    @staticmethod
    def update_state(x, y, yaw, velocity, steer, dt):
        new_x = x + velocity * np.cos(yaw) * dt
        new_y = y + velocity * np.sin(yaw) * dt
        new_yaw = yaw + (velocity / Config.WHEELBASE) * np.tan(steer) * dt
        return new_x, new_y, np.arctan2(np.sin(new_yaw), np.cos(new_yaw))
    
    @staticmethod
    def generate_trajectory(x, y, yaw, steer, direction, distance):
        x_list, y_list, yaw_list = [x], [y], [yaw]
        velocity = direction * 1.0
        num_steps = int(max(5, distance / 0.1))
        dt = distance / num_steps
        curr_x, curr_y, curr_yaw = x, y, yaw
        
        for _ in range(num_steps):
            curr_x, curr_y, curr_yaw = BicycleModel.update_state(
                curr_x, curr_y, curr_yaw, velocity, steer, dt
            )
            x_list.append(curr_x)
            y_list.append(curr_y)
            yaw_list.append(curr_yaw)
        
        return x_list, y_list, yaw_list

def get_road_center_at_x(x):
    """Get road center Y at position X"""
    return 25 + 12*np.sin(x/18)

def get_road_bounds_at_x(x):
    """Get road lower and upper bounds at X"""
    y_center = get_road_center_at_x(x)
    y_min = y_center - Config.ROAD_WIDTH/2
    y_max = y_center + Config.ROAD_WIDTH/2
    return y_min, y_max

def is_vehicle_on_road(x, y, yaw):
    """Check: Vehicle center must be on road WITH BUFFER from edges"""
    if x < 0 or x > 100:
        return False
    
    y_min, y_max = get_road_bounds_at_x(x)
    
    # Add buffer zone - keep vehicle away from boundaries
    y_min_safe = y_min + Config.BOUNDARY_BUFFER
    y_max_safe = y_max - Config.BOUNDARY_BUFFER
    
    # Vehicle center must be within safe zone
    if y < y_min_safe or y > y_max_safe:
        return False
    
    return True

class CollisionChecker:
    def __init__(self, obstacles):
        self.obstacles = obstacles
    
    def check_collision(self, x, y, yaw):
        # Check road constraint WITH BUFFER
        if not is_vehicle_on_road(x, y, yaw):
            return True
        
        # Check obstacles
        vehicle_corners = self._get_vehicle_corners(x, y, yaw)
        
        for obs in self.obstacles:
            ox, oy, ow, oh = obs
            obs_rect = (ox - Config.SAFETY_MARGIN, 
                       oy - Config.SAFETY_MARGIN,
                       ow + 2*Config.SAFETY_MARGIN,
                       oh + 2*Config.SAFETY_MARGIN)
            
            if self._rectangle_intersect(vehicle_corners, obs_rect):
                return True
        
        return False
    
    def _get_vehicle_corners(self, x, y, yaw):
        corners = np.array([
            [-Config.LENGTH*0.25, -Config.WIDTH/2],
            [-Config.LENGTH*0.25, Config.WIDTH/2],
            [Config.LENGTH*0.75, Config.WIDTH/2],
            [Config.LENGTH*0.75, -Config.WIDTH/2]
        ])
        
        cos_y = np.cos(yaw)
        sin_y = np.sin(yaw)
        
        rotated = np.zeros_like(corners)
        for i, corner in enumerate(corners):
            rotated[i, 0] = corner[0] * cos_y - corner[1] * sin_y + x
            rotated[i, 1] = corner[0] * sin_y + corner[1] * cos_y + y
        
        return rotated
    
    def _rectangle_intersect(self, vehicle_corners, obs_rect):
        ox, oy, ow, oh = obs_rect
        
        for corner in vehicle_corners:
            if ox <= corner[0] <= ox + ow and oy <= corner[1] <= oy + oh:
                return True
        
        obs_center = np.array([ox + ow/2, oy + oh/2])
        if self._point_in_polygon(obs_center, vehicle_corners):
            return True
        
        return False
    
    def _point_in_polygon(self, point, polygon):
        x, y = point
        n = len(polygon)
        inside = False
        
        j = n - 1
        for i in range(n):
            xi, yi = polygon[i]
            xj, yj = polygon[j]
            
            if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi) + xi):
                inside = not inside
            j = i
        
        return inside
    
    def check_path_collision(self, x_list, y_list, yaw_list):
        for x, y, yaw in zip(x_list, y_list, yaw_list):
            if self.check_collision(x, y, yaw):
                return True
        return False

class HybridAStar:
    def __init__(self, collision_checker):
        self.collision_checker = collision_checker
    
    def plan(self, start_x, start_y, start_yaw, goal_x, goal_y, goal_yaw, timeout=30):
        start_time = time.time()
        
        start_node = Node(
            f_cost=0, x=start_x, y=start_y, yaw=start_yaw,
            g_cost=0, parent=None
        )
        
        dist_to_goal = np.hypot(goal_x - start_x, goal_y - start_y)
        start_node.f_cost = dist_to_goal
        
        open_set = [start_node]
        heapq.heapify(open_set)
        closed_set = set()
        
        iterations = 0
        max_iterations = 100000
        
        while open_set and iterations < max_iterations:
            iterations += 1
            
            if time.time() - start_time > timeout:
                return None, time.time() - start_time, iterations
            
            current = heapq.heappop(open_set)
            
            grid_idx = (round(current.x / Config.XY_RESOLUTION),
                       round(current.y / Config.XY_RESOLUTION),
                       round(current.yaw / Config.YAW_RESOLUTION))
            
            if grid_idx in closed_set:
                continue
            
            closed_set.add(grid_idx)
            
            dist_to_goal = np.hypot(current.x - goal_x, current.y - goal_y)
            if dist_to_goal < 1.5:
                elapsed = time.time() - start_time
                return self._reconstruct_path(current), elapsed, iterations
            
            steer_angles = np.linspace(-Config.MAX_STEER, Config.MAX_STEER, Config.NUM_STEER_ACTIONS)
            
            for steer in steer_angles:
                for direction in [1]:
                    x_traj, y_traj, yaw_traj = BicycleModel.generate_trajectory(
                        current.x, current.y, current.yaw, steer, direction, Config.MOTION_STEP
                    )
                    
                    if self.collision_checker.check_path_collision(x_traj, y_traj, yaw_traj):
                        continue
                    
                    new_x, new_y, new_yaw = x_traj[-1], y_traj[-1], yaw_traj[-1]
                    new_g_cost = current.g_cost + Config.MOTION_STEP
                    
                    grid_idx_new = (round(new_x / Config.XY_RESOLUTION),
                                   round(new_y / Config.XY_RESOLUTION),
                                   round(new_yaw / Config.YAW_RESOLUTION))
                    
                    if grid_idx_new not in closed_set:
                        new_h = np.hypot(goal_x - new_x, goal_y - new_y)
                        new_f = new_g_cost + Config.H_WEIGHT * new_h
                        
                        new_node = Node(
                            f_cost=new_f,
                            x=new_x, y=new_y, yaw=new_yaw,
                            g_cost=new_g_cost,
                            parent=current
                        )
                        
                        heapq.heappush(open_set, new_node)
        
        return None, time.time() - start_time, iterations
    
    def _reconstruct_path(self, node):
        x_list, y_list, yaw_list = [], [], []
        current = node
        
        while current is not None:
            x_list.insert(0, current.x)
            y_list.insert(0, current.y)
            yaw_list.insert(0, current.yaw)
            current = current.parent
        
        return Path(x_list, y_list, yaw_list, node.g_cost)

def draw_curved_road(ax):
    """Draw curved road"""
    x_road = np.linspace(0, 100, 500)
    y_center = get_road_center_at_x(x_road)
    
    y_bottom = y_center - Config.ROAD_WIDTH/2
    y_top = y_center + Config.ROAD_WIDTH/2
    
    # Road fill
    ax.fill_between(x_road, y_bottom, y_top, color='darkgray', alpha=0.6, zorder=0)
    
    # Road center line only
    ax.plot(x_road, y_center, 'w--', lw=1, alpha=0.5, label='Road center')
    
    # Draw buffer zone (light color to show safe area)
    y_bottom_safe = y_bottom + Config.BOUNDARY_BUFFER
    y_top_safe = y_top - Config.BOUNDARY_BUFFER
    ax.fill_between(x_road, y_bottom_safe, y_top_safe, color='white', alpha=0.1, zorder=1)

def generate_random_obstacles_on_road(num_obstacles=2):
    """Generate obstacles ON road"""
    seed = int(datetime.now().timestamp() * 1000) % 1000000
    np.random.seed(seed)
    
    obstacles = []
    x_positions = np.sort(np.random.uniform(20, 80, num_obstacles))
    
    for x in x_positions:
        y_center = get_road_center_at_x(x)
        
        # Place on road
        if np.random.random() < 0.5:
            y = y_center - 2.0 + np.random.uniform(-0.2, 0.2)
        else:
            y = y_center + 1.0 + np.random.uniform(-0.2, 0.2)
        
        w = 2.8 + np.random.uniform(-0.2, 0.2)
        h = 1.0 + np.random.uniform(-0.1, 0.1)
        
        obstacles.append((x, y, w, h))
    
    return obstacles, seed

def compute_kinematics(x, y, yaw):
    """Calculate kinematics"""
    v_linear = [0.0]
    v_angular = [0.0]
    steering = [0.0]
    
    for i in range(1, len(x)):
        dx = x[i] - x[i-1]
        dy = y[i] - y[i-1]
        ds = np.hypot(dx, dy)
        v = ds
        v_linear.append(v)
        
        dyaw = np.arctan2(np.sin(yaw[i]-yaw[i-1]), np.cos(yaw[i]-yaw[i-1]))
        v_angular.append(dyaw)
        
        if abs(ds) > 1e-6:
            kappa = dyaw/ds
            delta = np.arctan2(kappa*Config.WHEELBASE, 1)
        else:
            delta = 0
        steering.append(np.rad2deg(delta))
    
    return v_linear, v_angular, steering

def create_animation(path, obstacles, filename):
    """Create animation"""
    print(f"  Creating animation: {filename}...")
    
    v_lin, v_ang, steer = compute_kinematics(path.x_list, path.y_list, path.yaw_list)
    
    fig, ax = plt.subplots(figsize=(16, 10))
    
    draw_curved_road(ax)
    
    # Obstacles
    for i, obs in enumerate(obstacles, 1):
        x, y, w, h = obs
        rect = Rectangle((x, y), w, h, linewidth=2, edgecolor='red', facecolor='orange', alpha=0.8)
        ax.add_patch(rect)
        ax.text(x + w/2, y + h/2, f'V{i}', ha='center', va='center', fontweight='bold', fontsize=9)
    
    # Path
    ax.plot(path.x_list, path.y_list, color='lime', linewidth=2.5, alpha=0.8, zorder=2)
    
    ax.set_xlim(-5, 105)
    ax.set_ylim(0, 55)
    ax.set_facecolor('lightgray')
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.2)
    ax.set_xlabel('X (meters)', fontsize=11, fontweight='bold')
    ax.set_ylabel('Y (meters)', fontsize=11, fontweight='bold')
    ax.legend(loc='upper left', fontsize=10)
    
    vehicle_patch = [None]
    
    # LARGE KINEMATICS
    kinematics_txt = ax.text(0.5, 0.5, '', transform=ax.transAxes, fontsize=22,
                             verticalalignment='center', horizontalalignment='center',
                             bbox=dict(boxstyle='round,pad=1.2', facecolor='yellow', 
                                      edgecolor='red', linewidth=5, alpha=0.95),
                             family='monospace', fontweight='bold', color='darkred')
    
    def draw_vehicle(ax, x0, y0, theta):
        corners = np.array([
            [-Config.LENGTH*0.25, -Config.WIDTH/2],
            [-Config.LENGTH*0.25, Config.WIDTH/2],
            [Config.LENGTH*0.75, Config.WIDTH/2],
            [Config.LENGTH*0.75, -Config.WIDTH/2]
        ])
        
        cos_y, sin_y = np.cos(theta), np.sin(theta)
        rotated = np.zeros_like(corners)
        for j, corner in enumerate(corners):
            rotated[j, 0] = corner[0] * cos_y - corner[1] * sin_y + x0
            rotated[j, 1] = corner[0] * sin_y + corner[1] * cos_y + y0
        
        return Polygon(rotated, color='cyan', alpha=0.95, edgecolor='darkblue', linewidth=2.5, zorder=10)
    
    def animate(i):
        nonlocal vehicle_patch
        if vehicle_patch[0]:
            vehicle_patch[0].remove()
        
        idx = min(int(i * len(path.x_list) / 150), len(path.x_list) - 1)
        x, y, yaw = path.x_list[idx], path.y_list[idx], path.yaw_list[idx]
        
        vehicle_patch[0] = draw_vehicle(ax, x, y, yaw)
        ax.add_patch(vehicle_patch[0])
        
        kin_text = f"v = {v_lin[idx]:.3f} m/s\n"
        kin_text += f"ω = {np.rad2deg(v_ang[idx]):.2f}°/s\n"
        kin_text += f"δ = {steer[idx]:.2f}°"
        kinematics_txt.set_text(kin_text)
        
        progress = int(100 * idx / (len(path.x_list) - 1)) if len(path.x_list) > 1 else 100
        ax.set_title(f'Autonomous Overtaking {progress}%', fontsize=14, fontweight='bold')
        
        return vehicle_patch[0], kinematics_txt
    
    ani = FuncAnimation(fig, animate, frames=150, interval=50, repeat=True)
    plt.tight_layout()
    ani.save(filename, writer='pillow', fps=20)
    plt.close()
    print(f"  ✓ Animation created!")

def main():
    print("="*80)
    print("HYBRID A* - CURVED ROAD (With Boundary Buffer)")
    print("="*80)
    print()
    
    start_x, start_y, start_yaw = 5.0, get_road_center_at_x(5.0), 0.0
    goal_x, goal_y, goal_yaw = 95.0, get_road_center_at_x(95.0), 0.0
    
    print("Generating obstacles...")
    obstacles, seed = generate_random_obstacles_on_road(num_obstacles=2)
    
    print(f"Seed: {seed}")
    print(f"Road width: {Config.ROAD_WIDTH}m")
    print(f"Safe zone (buffer): ±{Config.BOUNDARY_BUFFER}m from edges")
    print(f"Vehicle: {Config.WIDTH}m x {Config.LENGTH}m")
    print()
    for i, obs in enumerate(obstacles, 1):
        print(f"  Vehicle {i}: X={obs[0]:.1f}m, Y={obs[1]:.2f}m")
    print()
    
    print("Planning path (avoiding boundary)...")
    collision_checker = CollisionChecker(obstacles)
    planner = HybridAStar(collision_checker)
    
    path, elapsed_time, iterations = planner.plan(start_x, start_y, start_yaw, 
                                                   goal_x, goal_y, goal_yaw, timeout=30)
    
    print()
    if path:
        path_length = sum(np.hypot(np.diff(path.x_list), np.diff(path.y_list)))
        print("✓ PATH FOUND (vehicle stays away from boundary)!")
        print(f"  Time: {elapsed_time:.2f}s, Iterations: {iterations}")
        print(f"  Waypoints: {len(path.x_list)}, Length: {path_length:.2f}m")
        print()
    else:
        print("✗ NO PATH")
        return
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    print("Creating visualizations...")
    fig, ax = plt.subplots(figsize=(18, 10))
    
    draw_curved_road(ax)
    
    for i, obs in enumerate(obstacles, 1):
        x, y, w, h = obs
        rect = Rectangle((x, y), w, h, linewidth=2, edgecolor='red', facecolor='orange', alpha=0.8)
        ax.add_patch(rect)
        ax.text(x + w/2, y + h/2, f'V{i}', ha='center', va='center', fontweight='bold')
    
    ax.plot(path.x_list, path.y_list, color='lime', linewidth=4, alpha=0.8, zorder=2)
    
    for i in range(0, len(path.x_list), max(1, len(path.x_list)//12)):
        x, y, yaw = path.x_list[i], path.y_list[i], path.yaw_list[i]
        
        corners = np.array([
            [-Config.LENGTH*0.25, -Config.WIDTH/2],
            [-Config.LENGTH*0.25, Config.WIDTH/2],
            [Config.LENGTH*0.75, Config.WIDTH/2],
            [Config.LENGTH*0.75, -Config.WIDTH/2]
        ])
        
        cos_y, sin_y = np.cos(yaw), np.sin(yaw)
        rotated = np.zeros_like(corners)
        for j, corner in enumerate(corners):
            rotated[j, 0] = corner[0] * cos_y - corner[1] * sin_y + x
            rotated[j, 1] = corner[0] * sin_y + corner[1] * cos_y + y
        
        poly = Polygon(rotated, color='cyan', alpha=0.5, edgecolor='darkblue', linewidth=1.5, zorder=3)
        ax.add_patch(poly)
    
    ax.set_xlim(-5, 105)
    ax.set_ylim(0, 55)
    ax.set_facecolor('lightgray')
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.2)
    ax.set_xlabel('X (meters)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Y (meters)', fontsize=12, fontweight='bold')
    ax.set_title('Autonomous Overtaking - Safe Distance from Boundary', fontsize=14, fontweight='bold')
    
    path_img = f'overtaking_{timestamp}.png'
    plt.savefig(path_img, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"  ✓ {path_img}")
    
    anim_file = f'overtaking_{timestamp}.gif'
    create_animation(path, obstacles, anim_file)
    
    print()
    print("="*80)
    print("✓ COMPLETE!")
    print("="*80)
    print()

if __name__ == "__main__":
    main()

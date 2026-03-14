# Waypoint-based RL environments (NEW ARCHITECTURE)
from .coverage_grid import CoverageGrid, GridConfig, create_grid_from_config
from .waypoint_planner_env import WaypointPlannerEnv, make_waypoint_env
from .swarm_waypoint_env import SwarmWaypointWorld, SwarmWaypointVecEnv

# Core components (unchanged)
from .quadrotor import Quadrotor, QuadrotorParams, BatteryModel

# Legacy environments moved to archive/legacy/
# - SAREnv (RL tunes NMPC weights)
# - SwarmSAREnv
# - SwarmWorld
# - SwarmVecEnv

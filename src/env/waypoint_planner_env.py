"""
Single-drone waypoint planning environment for RL.

NEW ARCHITECTURE: RL selects target waypoints, NMPC executes with fixed weights.

Hierarchy:
  RL agent (2 Hz) → selects target cell from 5x5 grid
  NMPC (20 Hz)    → executes trajectory to reach cell center (fixed weights)
  Quadrotor (~100 Hz) → integrates dynamics

Mission:
  - Fly over search area to detect survivors (proximity-based)
  - RL decides WHERE to go, NMPC handles HOW to get there
  - Constraints: battery, no-fly zones, communication range

Observation space (~55 dim):
  - Drone state (12): position, velocity, attitude, rates
  - Mission status (6): battery, time_remaining, wind, survivors_found_ratio
  - Coverage map (25): 5x5 grid, 1.0=visited, 0.0=unvisited
  - NFZ map (25): 5x5 grid, 1.0=NFZ present
  - Coordination placeholder (9): for swarm extension
  - Target info (3): relative position to current target

Action space: Discrete(25) - select which cell to fly to

Reward structure:
  +5.0   per new cell covered
  +20.0  per survivor found
  +50.0  all survivors found (terminal bonus)
  -100.0 NFZ violation (terminal)
  -5.0   NFZ buffer zone proximity
  -0.1   energy usage (efficiency)
  -0.05  per step (time pressure)
"""

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from typing import Optional, Tuple, Dict, Any, List

from .quadrotor import Quadrotor, QuadrotorParams
from .coverage_grid import CoverageGrid, GridConfig
from ..mpc.nmpc import NMPC, NMPCParams


class WaypointPlannerEnv(gym.Env):
    """
    Single-drone waypoint planning environment.

    RL selects target grid cells, NMPC executes trajectory with fixed weights.
    """

    metadata = {'render_modes': ['human']}

    # Fixed NMPC weights for search mode
    SEARCH_WEIGHTS = {
        'Q': np.array([15.0, 15.0, 15.0,    # position (high priority)
                       2.0, 2.0, 2.0,        # velocity
                       5.0, 5.0, 2.0,        # attitude
                       1.0, 1.0, 1.0]),      # rates
        'R': np.array([1.5, 1.5, 1.5, 1.5])  # control cost
    }

    # Conservative weights when near NFZ
    CAUTIOUS_WEIGHTS = {
        'Q': np.array([20.0, 20.0, 20.0,    # position (very high)
                       3.0, 3.0, 3.0,        # velocity
                       8.0, 8.0, 3.0,        # attitude
                       2.0, 2.0, 2.0]),      # rates
        'R': np.array([2.0, 2.0, 2.0, 2.0])  # higher control cost
    }

    def __init__(self, config: Optional[Dict] = None):
        super().__init__()
        config = config or {}

        # Mission parameters
        self.area_size = config.get('area_size', 20.0)
        self.grid_size = config.get('grid_size', 5)
        self.flight_altitude = config.get('flight_altitude', 1.5)
        self.n_survivors = config.get('n_survivors', 10)
        self.detection_radius = config.get('detection_radius', 2.0)
        self.max_mission_time = config.get('max_mission_time', 180.0)
        self.comm_range = config.get('comm_range', 20.0)
        self.base_position = np.array(config.get('base_position', [0.0, 0.0, 0.0]))
        self.n_nfz = config.get('n_no_fly_zones', 3)
        self.nfz_radius = config.get('nfz_radius', 1.5)
        self.fixed_nfz_positions = config.get('fixed_nfz_positions', None)
        self.nfz_buffer_multiplier = config.get('nfz_buffer_multiplier', 2.0)
        self.battery_critical = config.get('battery_critical', 0.15)

        # Decision timing
        self.decision_interval = config.get('decision_interval', 2.0)  # RL decides every 2s
        self.target_reached_threshold = config.get('target_reached_threshold', 1.5)

        # Reward weights (configurable for ablation studies)
        rewards = config.get('rewards', {})
        self.rw_cell_coverage = rewards.get('cell_coverage', 5.0)
        self.rw_survivor_found = rewards.get('survivor_found', 20.0)
        self.rw_all_survivors_bonus = rewards.get('all_survivors_bonus', 50.0)
        self.rw_nfz_violation = rewards.get('nfz_violation', -100.0)
        self.rw_nfz_buffer_penalty = rewards.get('nfz_buffer_penalty', -5.0)
        self.rw_energy_penalty = rewards.get('energy_penalty', -0.1)
        self.rw_time_penalty = rewards.get('time_penalty', -0.05)
        self.rw_target_reached_bonus = rewards.get('target_reached_bonus', 0.5)
        self.rw_frontier_bonus = rewards.get('frontier_bonus', 0.0)

        # Wind parameters
        self.wind_max = config.get('wind_max', 0.05)
        self.wind_gust_prob = config.get('wind_gust_prob', 0.01)

        # Inner loop parameters
        self.nmpc_dt = config.get('nmpc_dt', 0.05)
        self.sim_dt = config.get('sim_dt', 0.01)
        self.nmpc_steps_per_decision = int(self.decision_interval / self.nmpc_dt)

        # Use cautious weights near NFZ
        self.use_adaptive_weights = config.get('use_adaptive_weights', True)
        self.nfz_cautious_distance = config.get('nfz_cautious_distance', 3.0)

        # Dynamic NFZ parameters
        self.dynamic_nfz = config.get('dynamic_nfz', False)
        self.nfz_shift_times = config.get('nfz_shift_times', [60.0, 120.0])
        self.nfz_shift_radius = config.get('nfz_shift_radius', 3.0)
        self._nfz_shifts_applied = set()

        # Initialize coverage grid
        grid_config = GridConfig(
            area_size=self.area_size,
            grid_size=self.grid_size,
            flight_altitude=self.flight_altitude
        )
        self.grid = CoverageGrid(grid_config)

        # Initialize quadrotor and NMPC
        self.quad = Quadrotor(params=QuadrotorParams(), dt=self.sim_dt)
        self.nmpc = NMPC(params=NMPCParams(dt=self.nmpc_dt))
        self._set_search_weights()

        # Observation space: ~80 dimensions
        # - Drone state (12)
        # - Mission status (6): battery, time_remaining, wind(3), survivors_ratio
        # - Coverage map (25)
        # - NFZ map (25)
        # - Coordination placeholder (9): 3 nearest drones × 3 coords (zeros for single)
        # - Target info (3): relative position to current target
        self.obs_dim = 12 + 6 + 25 + 25 + 9 + 3
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.obs_dim,), dtype=np.float64
        )

        # Action space: discrete cell selection
        self.n_actions = self.grid_size * self.grid_size
        self.action_space = spaces.Discrete(self.n_actions)

        # State variables
        self.survivors = None
        self.survivors_found = None
        self.no_fly_zones = None
        self.current_target_idx = None
        self.current_target_pos = None
        self.mission_time = 0.0
        self.wind_force = np.zeros(3)
        self.total_energy = 0.0
        self.n_steps = 0
        self.prev_coverage_ratio = 0.0
        self.newly_found_survivors = 0

    def _set_search_weights(self):
        """Apply search mode NMPC weights."""
        self.nmpc.set_weights(self.SEARCH_WEIGHTS['Q'], self.SEARCH_WEIGHTS['R'])

    def _set_cautious_weights(self):
        """Apply cautious NMPC weights near NFZ."""
        self.nmpc.set_weights(self.CAUTIOUS_WEIGHTS['Q'], self.CAUTIOUS_WEIGHTS['R'])

    def _generate_survivors(self, rng: np.random.Generator) -> np.ndarray:
        """Place survivors randomly in search area, avoiding NFZs."""
        half = self.area_size / 2.0 - 1.0
        survivors = []
        max_attempts = 100

        for _ in range(self.n_survivors):
            for _ in range(max_attempts):
                xy = rng.uniform(-half, half, size=2)
                # Check distance from NFZs
                valid = True
                for nfz in self.no_fly_zones:
                    if np.linalg.norm(xy - nfz) < self.nfz_radius + 0.5:
                        valid = False
                        break
                if valid:
                    survivors.append(xy)
                    break
            else:
                survivors.append(rng.uniform(-half, half, size=2))

        xy = np.array(survivors)
        z = np.zeros((self.n_survivors, 1))
        return np.hstack([xy, z])

    def _generate_nfz(self, rng: np.random.Generator) -> np.ndarray:
        """Place no-fly zone centers with minimum separation."""
        half = self.area_size / 2.0 - 2.0
        min_separation = 5.0
        nfz_centers = []
        max_attempts = 100

        for _ in range(self.n_nfz):
            for _ in range(max_attempts):
                xy = rng.uniform(-half, half, size=2)
                # Avoid placing NFZ at center where drone starts
                if np.linalg.norm(xy) < 3.0:
                    continue
                valid = all(
                    np.linalg.norm(xy - existing) >= min_separation
                    for existing in nfz_centers
                )
                if valid:
                    nfz_centers.append(xy)
                    break
            else:
                xy = rng.uniform(-half, half, size=2)
                nfz_centers.append(xy)

        return np.array(nfz_centers)

    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None) -> Tuple[np.ndarray, Dict]:
        super().reset(seed=seed)
        rng = self.np_random

        # Reset drone at base
        self.quad.reset(pos=self.base_position.copy())

        # Generate mission elements
        if self.fixed_nfz_positions is not None:
            self.no_fly_zones = np.array(self.fixed_nfz_positions, dtype=np.float64)
            self.n_nfz = len(self.no_fly_zones)
        else:
            self.no_fly_zones = self._generate_nfz(rng)
        self.survivors = self._generate_survivors(rng)
        self.survivors_found = np.zeros(self.n_survivors, dtype=bool)

        # Reset coverage grid and mark NFZs
        self.grid.reset()
        self.grid.set_no_fly_zones(self.no_fly_zones, self.nfz_radius)

        # Pass NFZ positions to NMPC for hard constraints
        nfz_array = np.array(self.no_fly_zones) if self.no_fly_zones is not None and len(self.no_fly_zones) > 0 else np.zeros((0, 2))
        self.nmpc.set_nfz(nfz_array)

        # Initialize target to center cell
        center_idx = self.n_actions // 2
        self.current_target_idx = center_idx
        self.current_target_pos = self.grid.index_to_position(center_idx)

        # Reset mission state
        self.mission_time = 0.0
        self.total_energy = 0.0
        self.n_steps = 0
        self.prev_coverage_ratio = 0.0
        self.newly_found_survivors = 0
        self._nfz_shifts_applied = set()

        # Random wind
        angle = rng.uniform(0, 2 * np.pi)
        magnitude = rng.uniform(0, self.wind_max * 0.5)
        self.wind_force = np.array([
            magnitude * np.cos(angle),
            magnitude * np.sin(angle),
            0.0
        ])
        self.quad.set_wind(self.wind_force)

        return self._get_obs(), self._get_info()

    def _get_reference_trajectory(self) -> np.ndarray:
        """Build reference trajectory toward current target for NMPC horizon."""
        N = self.nmpc.params.N
        refs = []
        current_pos = self.quad.position
        target = self.current_target_pos

        for k in range(N + 1):
            # Linear interpolation toward target
            alpha = min(1.0, (k * self.nmpc_dt) / max(self.decision_interval, 0.1))
            interp_pos = current_pos + alpha * (target - current_pos)
            ref_state = np.zeros(12)
            ref_state[:3] = interp_pos
            refs.append(ref_state)

        return np.array(refs)

    def _check_nfz_proximity(self) -> Tuple[bool, float]:
        """
        Check if drone is inside or near NFZ.

        Returns:
            (inside_nfz, min_distance)
        """
        pos_2d = self.quad.position[:2]
        min_dist = float('inf')

        for nfz in self.no_fly_zones:
            dist = np.linalg.norm(pos_2d - nfz)
            min_dist = min(min_dist, dist)

        inside = min_dist < self.nfz_radius
        return inside, min_dist

    def _check_survivor_detection(self):
        """Check and update survivor detection."""
        newly_found = 0
        for i in range(self.n_survivors):
            if not self.survivors_found[i]:
                dist = np.linalg.norm(self.quad.position - self.survivors[i])
                if dist < self.detection_radius:
                    self.survivors_found[i] = True
                    newly_found += 1
        return newly_found

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        Execute one RL decision step.

        Args:
            action: Cell index to fly to (0 to n_cells-1)

        Returns:
            observation, reward, terminated, truncated, info
        """
        self.n_steps += 1

        # Decode action to target position
        action = int(action) % self.n_actions  # Ensure valid
        self.current_target_idx = action
        self.current_target_pos = self.grid.action_to_position(action)

        # Track metrics before inner loop
        prev_coverage = self.grid.get_coverage_ratio()
        prev_survivors = np.sum(self.survivors_found)

        # Execute inner loop (NMPC + dynamics)
        step_energy = 0.0
        target_reached = False
        terminated = False
        nfz_violation = False
        sim_substeps = int(self.nmpc_dt / self.sim_dt)

        for _ in range(self.nmpc_steps_per_decision):
            if self.mission_time >= self.max_mission_time:
                break
            if self.quad.battery.remaining <= 0:
                break

            # Check NFZ proximity and adapt weights
            inside_nfz, nfz_dist = self._check_nfz_proximity()
            if inside_nfz:
                nfz_violation = True
                break

            if self.use_adaptive_weights:
                if nfz_dist < self.nfz_cautious_distance:
                    self._set_cautious_weights()
                else:
                    self._set_search_weights()

            # Dynamic NFZ shifts
            self._maybe_shift_nfz()

            # Get NMPC reference and solve
            ref_traj = self._get_reference_trajectory()
            result = self.nmpc.solve(self.quad.state.copy(), ref_traj)
            u_opt = result['u_opt']

            # Execute at sim frequency
            for _ in range(sim_substeps):
                state, batt = self.quad.step(u_opt)
                self.mission_time += self.sim_dt

                # Wind gusts
                if self.np_random.random() < self.wind_gust_prob:
                    gust = self.np_random.normal(0, self.wind_max * 0.3, size=3)
                    self.quad.set_wind(self.wind_force + gust)
                else:
                    self.quad.set_wind(self.wind_force)

            # Track energy
            step_energy += abs(u_opt[0]) * self.nmpc_dt

            # Update coverage
            self.grid.update_coverage(self.quad.position, self.detection_radius)

            # Check survivor detection
            self._check_survivor_detection()

            # Check if target reached
            dist_to_target = np.linalg.norm(
                self.quad.position[:2] - self.current_target_pos[:2]
            )
            if dist_to_target < self.target_reached_threshold:
                target_reached = True

        self.total_energy += step_energy

        # Compute reward
        reward = self._compute_reward(
            prev_coverage=prev_coverage,
            prev_survivors=int(prev_survivors),
            step_energy=step_energy,
            target_reached=target_reached,
            nfz_violation=nfz_violation,
        )

        # Check termination conditions
        truncated = False

        if nfz_violation:
            terminated = True
            reward += self.rw_nfz_violation

        if self.quad.battery.remaining <= 0:
            terminated = True
            dist_to_base = np.linalg.norm(self.quad.position - self.base_position)
            if dist_to_base > 2.0:
                reward -= 50.0

        if self.mission_time >= self.max_mission_time:
            truncated = True

        if np.all(self.survivors_found):
            terminated = True
            reward += self.rw_all_survivors_bonus

        if self.quad.state[2] < 0.05 and self.mission_time > 1.0:
            terminated = True
            reward -= 50.0

        return self._get_obs(), reward, terminated, truncated, self._get_info()

    def _compute_reward(
        self,
        prev_coverage: float,
        prev_survivors: int,
        step_energy: float,
        target_reached: bool,
        nfz_violation: bool
    ) -> float:
        """Compute step reward using configurable weights."""
        reward = 0.0

        # Coverage reward per new cell covered
        new_coverage = self.grid.get_coverage_ratio()
        n_new_cells = (new_coverage - prev_coverage) * (
            self.n_actions - np.sum(self.grid.nfz_mask > 0.5)
        )
        reward += self.rw_cell_coverage * n_new_cells

        # Survivor detection reward per survivor found
        current_survivors = np.sum(self.survivors_found)
        new_survivors = current_survivors - prev_survivors
        reward += self.rw_survivor_found * new_survivors

        # Energy efficiency penalty
        hover_energy = self.quad.hover_thrust * self.decision_interval
        energy_ratio = step_energy / max(hover_energy, 1e-6)
        reward += self.rw_energy_penalty * max(0, energy_ratio - 1.0)

        # Time pressure
        reward += self.rw_time_penalty

        # NFZ buffer zone penalty
        if self.rw_nfz_buffer_penalty != 0:
            _, nfz_dist = self._check_nfz_proximity()
            buffer_zone = self.nfz_radius * self.nfz_buffer_multiplier
            if nfz_dist < buffer_zone:
                buffer_width = buffer_zone - self.nfz_radius
                buffer_scale = 1.0 - (nfz_dist - self.nfz_radius) / max(buffer_width, 1e-6)
                buffer_scale = max(0, buffer_scale)
                reward += self.rw_nfz_buffer_penalty * buffer_scale

        # Small bonus for reaching target efficiently
        if target_reached:
            reward += self.rw_target_reached_bonus

        # Frontier-informed reward shaping
        if self.rw_frontier_bonus != 0:
            frontier_cells = self._compute_frontier_cells()
            if self.current_target_idx in frontier_cells:
                reward += self.rw_frontier_bonus

        return reward

    def _compute_frontier_cells(self) -> List[int]:
        """Compute frontier cells (Yamauchi 1997): unvisited cells adjacent to visited cells."""
        coverage_map = self.grid.get_coverage_map()
        nfz_map = self.grid.get_nfz_map()
        grid_size = self.grid_size
        frontier_cells = []

        for i in range(self.n_actions):
            if coverage_map[i] > 0.5 or nfz_map[i] > 0.5:
                continue
            row_i, col_i = i // grid_size, i % grid_size
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]:
                nr, nc = row_i + dr, col_i + dc
                if 0 <= nr < grid_size and 0 <= nc < grid_size:
                    ni = nr * grid_size + nc
                    if coverage_map[ni] > 0.5:
                        frontier_cells.append(i)
                        break
        return frontier_cells

    def _maybe_shift_nfz(self):
        """Shift NFZ positions at predefined times (simulates dynamic hazards like wildfire)."""
        if not self.dynamic_nfz:
            return
        for i, shift_time in enumerate(self.nfz_shift_times):
            if i not in self._nfz_shifts_applied and self.mission_time >= shift_time:
                self._nfz_shifts_applied.add(i)
                self._apply_nfz_shift()

    def _apply_nfz_shift(self):
        """Randomly shift each NFZ position within nfz_shift_radius."""
        for j in range(len(self.no_fly_zones)):
            angle = self.np_random.uniform(0, 2 * np.pi)
            dist = self.np_random.uniform(0.5, self.nfz_shift_radius)
            shift = np.array([dist * np.cos(angle), dist * np.sin(angle)])
            new_pos = self.no_fly_zones[j] + shift
            # Clamp to area bounds with margin
            margin = self.nfz_radius + 1.0
            new_pos = np.clip(new_pos, -self.area_size / 2.0 + margin, self.area_size / 2.0 - margin)
            self.no_fly_zones[j] = new_pos

        # Update grid NFZ mask and NMPC constraints
        self.grid.set_no_fly_zones(self.no_fly_zones, self.nfz_radius)
        nfz_array = np.array(self.no_fly_zones)
        self.nmpc.set_nfz(nfz_array)

    def _get_obs(self) -> np.ndarray:
        """Build observation vector."""
        # Drone state (12)
        state = self.quad.state.copy()

        # Mission status (6)
        battery = self.quad.battery.remaining
        time_remaining = (self.max_mission_time - self.mission_time) / self.max_mission_time
        wind = self.wind_force.copy()
        survivors_ratio = np.sum(self.survivors_found) / self.n_survivors
        mission_status = np.concatenate([
            [battery, time_remaining],
            wind,
            [survivors_ratio]
        ])

        # Coverage map (25)
        coverage_map = self.grid.get_coverage_map()

        # NFZ map (25)
        nfz_map = self.grid.get_nfz_map()

        # Coordination placeholder (9) - zeros for single drone
        coord_placeholder = np.zeros(9)

        # Target info (3)
        target_rel = self.current_target_pos - self.quad.position

        obs = np.concatenate([
            state,              # 12
            mission_status,     # 6
            coverage_map,       # 25
            nfz_map,           # 25
            coord_placeholder,  # 9
            target_rel          # 3
        ])  # Total: 80

        return obs.astype(np.float64)

    def _get_info(self) -> Dict[str, Any]:
        """Get episode info dict."""
        return {
            'survivors_found': int(np.sum(self.survivors_found)),
            'total_survivors': self.n_survivors,
            'coverage_ratio': self.grid.get_coverage_ratio(),
            'battery': self.quad.battery.remaining,
            'mission_time': self.mission_time,
            'total_energy': self.total_energy,
            'position': self.quad.position.tolist(),
            'n_steps': self.n_steps,
            'current_target': self.current_target_idx,
        }

    def render(self):
        """Render is not implemented for terminal use."""
        pass

    def close(self):
        """Clean up resources."""
        pass


# Convenience function for creating env from config file
def make_waypoint_env(config: Dict) -> WaypointPlannerEnv:
    """Create WaypointPlannerEnv from config dict."""
    return WaypointPlannerEnv(config)

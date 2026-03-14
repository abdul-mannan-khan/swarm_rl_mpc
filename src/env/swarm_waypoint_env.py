"""
Multi-drone swarm waypoint planning environment.

NEW ARCHITECTURE: Each drone RL agent selects target cells, NMPC executes with fixed weights.

Decentralized training with parameter sharing:
- Each drone has local observation (state, coverage, neighbors)
- VecEnv maps slots to (world, drone) pairs
- Single PPO policy applied to all drones (parameter sharing)

Observation space per drone (~80 dimensions):
  - Drone state (12): position, velocity, attitude, rates
  - Mission status (6): battery, time_remaining, wind, survivors_found_ratio
  - Coverage map (25): 5x5 grid, shared across swarm
  - NFZ map (25): 5x5 grid
  - Coordination (9): 3 nearest drones × 3 relative coords
  - Target info (3): relative position to current target

Action space per drone: Discrete(25) - select which cell to fly to

Reward structure:
  +5.0   per new cell covered (shared credit)
  +20.0  per survivor found (shared credit)
  +50.0  all survivors found (terminal bonus)
  -100.0 NFZ violation (terminal, per-drone)
  -10.0  inter-drone collision (per-drone)
  -5.0   NFZ buffer zone proximity (per-drone)
  -0.1   energy usage (per-drone)
  -0.05  per step (time pressure)
  +0.5   drone spread bonus (coordination, per-drone)
"""

import numpy as np
from gymnasium import spaces
from stable_baselines3.common.vec_env.base_vec_env import VecEnv
from typing import Dict, List, Tuple, Optional

from .quadrotor import Quadrotor, QuadrotorParams
from .coverage_grid import CoverageGrid, GridConfig
from ..mpc.nmpc import NMPC, NMPCParams


class SwarmWaypointWorld:
    """
    Multi-drone world for waypoint planning (not a gym.Env).

    This is the physics engine that simulates N drones in a shared environment.
    The SwarmWaypointVecEnv wraps multiple worlds for parallel training.
    """

    OBS_DIM = 80   # Per-drone observation
    ACT_DIM = 1    # Discrete action (cell index)
    N_ACTIONS = 25  # 5x5 grid

    # Fixed NMPC weights
    SEARCH_WEIGHTS = {
        'Q': np.array([15.0, 15.0, 15.0, 2.0, 2.0, 2.0, 5.0, 5.0, 2.0, 1.0, 1.0, 1.0]),
        'R': np.array([1.5, 1.5, 1.5, 1.5])
    }
    CAUTIOUS_WEIGHTS = {
        'Q': np.array([20.0, 20.0, 20.0, 3.0, 3.0, 3.0, 8.0, 8.0, 3.0, 2.0, 2.0, 2.0]),
        'R': np.array([2.0, 2.0, 2.0, 2.0])
    }

    def __init__(self, config: Dict = None):
        config = config or {}

        # Swarm parameters
        self.n_drones = config.get('n_drones', 4)
        self.collision_radius = config.get('collision_radius', 0.5)

        # Mission parameters
        self.area_size = config.get('area_size', 20.0)
        self.grid_size = config.get('grid_size', 5)
        self.flight_altitude = config.get('flight_altitude', 1.5)
        self.n_survivors = config.get('n_survivors', 10)
        self.detection_radius = config.get('detection_radius', 2.0)
        self.max_mission_time = config.get('max_mission_time', 180.0)
        self.n_nfz = config.get('n_no_fly_zones', 3)
        self.nfz_radius = config.get('nfz_radius', 1.5)

        # Decision timing
        self.decision_interval = config.get('decision_interval', 2.0)
        self.target_reached_threshold = config.get('target_reached_threshold', 1.5)

        # Inner loop timing
        self.nmpc_dt = config.get('nmpc_dt', 0.05)
        self.sim_dt = config.get('sim_dt', 0.01)
        self.nmpc_steps_per_decision = int(self.decision_interval / self.nmpc_dt)

        # Adaptive weights
        self.use_adaptive_weights = config.get('use_adaptive_weights', True)
        self.nfz_cautious_distance = config.get('nfz_cautious_distance', 3.0)

        # Wind
        self.wind_max = config.get('wind_max', 0.05)
        self.wind_gust_prob = config.get('wind_gust_prob', 0.01)

        # Initialize coverage grid
        grid_config = GridConfig(
            area_size=self.area_size,
            grid_size=self.grid_size,
            flight_altitude=self.flight_altitude
        )
        self.grid = CoverageGrid(grid_config)

        # Initialize drones and controllers
        self.drones: List[Quadrotor] = []
        self.nmpcs: List[NMPC] = []
        for _ in range(self.n_drones):
            self.drones.append(Quadrotor(params=QuadrotorParams(), dt=self.sim_dt))
            self.nmpcs.append(NMPC(params=NMPCParams(dt=self.nmpc_dt)))

        # State
        self.survivors = None
        self.survivors_found = None
        self.no_fly_zones = None
        self.drone_targets = None  # Current target cell per drone
        self.drone_target_positions = None
        self.mission_time = 0.0
        self.wind_force = np.zeros(3)
        self.drone_energies = None
        self.drone_collisions = None
        self.nfz_violations = None
        self.rng = np.random.default_rng()

    def reset(self, seed: int = None):
        """Reset world to initial state."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        # Generate mission elements
        self.no_fly_zones = self._generate_nfz()
        self.survivors = self._generate_survivors()
        self.survivors_found = np.zeros(self.n_survivors, dtype=bool)

        # Reset grid
        self.grid.reset()
        self.grid.set_no_fly_zones(self.no_fly_zones, self.nfz_radius)

        # Reset drones in spread formation
        start_positions = self._generate_start_positions()
        for i, drone in enumerate(self.drones):
            drone.reset(pos=start_positions[i])

        # Initialize targets (each drone starts targeting a different cell)
        n_cells = self.grid_size * self.grid_size
        self.drone_targets = np.zeros(self.n_drones, dtype=np.int32)
        self.drone_target_positions = np.zeros((self.n_drones, 3))

        # Assign initial spread targets
        for i in range(self.n_drones):
            # Assign to quadrants
            quadrant = i % 4
            row = (quadrant // 2) * (self.grid_size - 1)
            col = (quadrant % 2) * (self.grid_size - 1)
            target_idx = row * self.grid_size + col
            self.drone_targets[i] = target_idx
            self.drone_target_positions[i] = self.grid.index_to_position(target_idx)

        # Reset state
        self.mission_time = 0.0
        self.drone_energies = np.zeros(self.n_drones)
        self.drone_collisions = np.zeros(self.n_drones, dtype=bool)
        self.nfz_violations = np.zeros(self.n_drones, dtype=bool)

        # Random wind
        angle = self.rng.uniform(0, 2 * np.pi)
        magnitude = self.rng.uniform(0, self.wind_max * 0.5)
        self.wind_force = np.array([magnitude * np.cos(angle), magnitude * np.sin(angle), 0.0])
        for drone in self.drones:
            drone.set_wind(self.wind_force)

    def _generate_start_positions(self) -> np.ndarray:
        """Generate spread start positions for drones."""
        positions = np.zeros((self.n_drones, 3))
        spacing = 2.0
        offset = (self.n_drones - 1) * spacing / 2

        for i in range(self.n_drones):
            positions[i] = [
                (i % 2) * spacing - spacing / 2,
                (i // 2) * spacing - offset / 2,
                self.flight_altitude
            ]
        return positions

    def _generate_nfz(self) -> np.ndarray:
        """Generate no-fly zones."""
        half = self.area_size / 2.0 - 2.0
        min_separation = 5.0
        nfz_centers = []

        for _ in range(self.n_nfz):
            for _ in range(100):
                xy = self.rng.uniform(-half, half, size=2)
                if np.linalg.norm(xy) < 4.0:
                    continue
                valid = all(np.linalg.norm(xy - e) >= min_separation for e in nfz_centers)
                if valid:
                    nfz_centers.append(xy)
                    break
            else:
                nfz_centers.append(self.rng.uniform(-half, half, size=2))

        return np.array(nfz_centers)

    def _generate_survivors(self) -> np.ndarray:
        """Generate survivor positions."""
        half = self.area_size / 2.0 - 1.0
        survivors = []

        for _ in range(self.n_survivors):
            for _ in range(100):
                xy = self.rng.uniform(-half, half, size=2)
                valid = all(np.linalg.norm(xy - nfz) >= self.nfz_radius + 0.5
                           for nfz in self.no_fly_zones)
                if valid:
                    survivors.append(xy)
                    break
            else:
                survivors.append(self.rng.uniform(-half, half, size=2))

        xy = np.array(survivors)
        z = np.zeros((self.n_survivors, 1))
        return np.hstack([xy, z])

    def apply_actions(self, actions: np.ndarray):
        """
        Apply discrete actions (cell selections) for all drones.

        Args:
            actions: (n_drones,) array of cell indices
        """
        n_cells = self.grid_size * self.grid_size
        for i in range(self.n_drones):
            action = int(actions[i]) % n_cells
            self.drone_targets[i] = action
            self.drone_target_positions[i] = self.grid.index_to_position(action)

    def step(self):
        """
        Execute one decision interval (inner NMPC loop for all drones).

        Returns:
            (terminated, truncated)
        """
        sim_substeps = int(self.nmpc_dt / self.sim_dt)
        step_energies = np.zeros(self.n_drones)

        for _ in range(self.nmpc_steps_per_decision):
            if self.mission_time >= self.max_mission_time:
                break

            # Check termination conditions
            if np.any(self.nfz_violations):
                break

            for i, (drone, nmpc) in enumerate(zip(self.drones, self.nmpcs)):
                if self.nfz_violations[i]:
                    continue

                # Check NFZ proximity
                inside_nfz, nfz_dist = self._check_nfz(drone.position)
                if inside_nfz:
                    self.nfz_violations[i] = True
                    continue

                # Adaptive weights
                if self.use_adaptive_weights:
                    if nfz_dist < self.nfz_cautious_distance:
                        nmpc.set_weights(self.CAUTIOUS_WEIGHTS['Q'], self.CAUTIOUS_WEIGHTS['R'])
                    else:
                        nmpc.set_weights(self.SEARCH_WEIGHTS['Q'], self.SEARCH_WEIGHTS['R'])

                # Get reference trajectory
                ref_traj = self._get_reference_trajectory(drone, self.drone_target_positions[i])
                result = nmpc.solve(drone.state.copy(), ref_traj)
                u_opt = result['u_opt']

                # Execute at sim frequency
                for _ in range(sim_substeps):
                    drone.step(u_opt)

                    # Wind gusts
                    if self.rng.random() < self.wind_gust_prob:
                        gust = self.rng.normal(0, self.wind_max * 0.3, size=3)
                        drone.set_wind(self.wind_force + gust)
                    else:
                        drone.set_wind(self.wind_force)

                step_energies[i] += abs(u_opt[0]) * self.nmpc_dt

            self.mission_time += self.nmpc_dt

            # Update coverage (all drones contribute)
            positions = np.array([d.position for d in self.drones])
            self.grid.update_coverage_multi(positions, self.detection_radius)

            # Check survivor detection
            self._check_survivor_detection()

            # Check collisions
            self._check_collisions()

        self.drone_energies += step_energies

        # Determine termination
        terminated = False
        truncated = False

        if np.any(self.nfz_violations):
            terminated = True
        if np.all(self.survivors_found):
            terminated = True
        if self.mission_time >= self.max_mission_time:
            truncated = True

        return terminated, truncated

    def _check_nfz(self, position: np.ndarray) -> Tuple[bool, float]:
        """Check NFZ proximity."""
        pos_2d = position[:2]
        min_dist = float('inf')
        for nfz in self.no_fly_zones:
            dist = np.linalg.norm(pos_2d - nfz)
            min_dist = min(min_dist, dist)
        inside = min_dist < self.nfz_radius
        return inside, min_dist

    def _check_survivor_detection(self):
        """Check if any drone detects survivors."""
        for i in range(self.n_survivors):
            if self.survivors_found[i]:
                continue
            for drone in self.drones:
                dist = np.linalg.norm(drone.position - self.survivors[i])
                if dist < self.detection_radius:
                    self.survivors_found[i] = True
                    break

    def _check_collisions(self):
        """Check inter-drone collisions."""
        for i in range(self.n_drones):
            for j in range(i + 1, self.n_drones):
                dist = np.linalg.norm(self.drones[i].position - self.drones[j].position)
                if dist < self.collision_radius:
                    self.drone_collisions[i] = True
                    self.drone_collisions[j] = True

    def _get_reference_trajectory(self, drone: Quadrotor, target: np.ndarray) -> np.ndarray:
        """Build reference trajectory for NMPC."""
        N = self.nmpcs[0].params.N
        refs = []
        current_pos = drone.position

        for k in range(N + 1):
            alpha = min(1.0, (k * self.nmpc_dt) / max(self.decision_interval, 0.1))
            interp_pos = current_pos + alpha * (target - current_pos)
            ref_state = np.zeros(12)
            ref_state[:3] = interp_pos
            refs.append(ref_state)

        return np.array(refs)

    def get_drone_obs(self, drone_idx: int) -> np.ndarray:
        """Get observation for a specific drone."""
        drone = self.drones[drone_idx]

        # Drone state (12)
        state = drone.state.copy()

        # Mission status (6)
        battery = drone.battery.remaining
        time_remaining = (self.max_mission_time - self.mission_time) / self.max_mission_time
        survivors_ratio = np.sum(self.survivors_found) / self.n_survivors
        mission_status = np.concatenate([
            [battery, time_remaining],
            self.wind_force,
            [survivors_ratio]
        ])

        # Coverage map (25)
        coverage_map = self.grid.get_coverage_map()

        # NFZ map (25)
        nfz_map = self.grid.get_nfz_map()

        # Coordination: 3 nearest drones relative positions (9)
        coord = np.zeros(9)
        other_positions = []
        for i, other_drone in enumerate(self.drones):
            if i != drone_idx:
                other_positions.append(other_drone.position - drone.position)

        other_positions.sort(key=lambda p: np.linalg.norm(p))
        for i, rel_pos in enumerate(other_positions[:3]):
            coord[i*3:(i+1)*3] = rel_pos

        # Target info (3)
        target_rel = self.drone_target_positions[drone_idx] - drone.position

        obs = np.concatenate([
            state,          # 12
            mission_status, # 6
            coverage_map,   # 25
            nfz_map,        # 25
            coord,          # 9
            target_rel      # 3
        ])  # Total: 80

        return obs.astype(np.float64)

    def get_drone_reward(self, drone_idx: int, prev_coverage: float, prev_survivors: int) -> float:
        """Compute reward for a specific drone."""
        reward = 0.0

        # Shared coverage reward
        new_coverage = self.grid.get_coverage_ratio()
        n_valid_cells = self.grid.config.n_cells - np.sum(self.grid.nfz_mask > 0.5)
        n_new_cells = (new_coverage - prev_coverage) * n_valid_cells
        reward += 5.0 * n_new_cells / self.n_drones  # Split among drones

        # Shared survivor reward
        current_survivors = np.sum(self.survivors_found)
        new_survivors = current_survivors - prev_survivors
        reward += 20.0 * new_survivors / self.n_drones  # Split

        # Per-drone energy penalty
        hover_energy = self.drones[drone_idx].hover_thrust * self.decision_interval
        energy_ratio = self.drone_energies[drone_idx] / max(hover_energy, 1e-6)
        reward -= 0.1 * max(0, energy_ratio - 1.0)

        # Time pressure
        reward -= 0.05

        # Per-drone NFZ buffer penalty
        _, nfz_dist = self._check_nfz(self.drones[drone_idx].position)
        buffer_zone = self.nfz_radius * 2.0
        if nfz_dist < buffer_zone and nfz_dist > self.nfz_radius:
            buffer_penalty = 5.0 * (1.0 - (nfz_dist - self.nfz_radius) / self.nfz_radius)
            reward -= max(0, buffer_penalty)

        # Per-drone collision penalty
        if self.drone_collisions[drone_idx]:
            reward -= 10.0

        # Spread bonus: reward for being far from other drones
        min_dist_to_other = float('inf')
        for i, other_drone in enumerate(self.drones):
            if i != drone_idx:
                dist = np.linalg.norm(self.drones[drone_idx].position - other_drone.position)
                min_dist_to_other = min(min_dist_to_other, dist)

        if min_dist_to_other > 3.0:  # Good spread
            reward += 0.5

        return reward

    def get_info(self) -> Dict:
        """Get episode info."""
        return {
            'survivors_found': int(np.sum(self.survivors_found)),
            'total_survivors': self.n_survivors,
            'coverage_ratio': self.grid.get_coverage_ratio(),
            'mission_time': self.mission_time,
            'nfz_violations': int(np.sum(self.nfz_violations)),
            'collisions': int(np.sum(self.drone_collisions)),
        }


class SwarmWaypointVecEnv(VecEnv):
    """
    VecEnv wrapper for multi-drone waypoint planning.

    Each VecEnv slot = one drone. M worlds × N drones = M*N slots.
    SB3's PPO applies the same policy to all slots (parameter sharing).
    """

    def __init__(self, config: Dict = None, n_worlds: int = 1, seed: int = 0):
        config = config or {}
        self.config = config
        self.n_worlds = n_worlds
        self.n_drones = config.get('n_drones', 4)
        self.base_seed = seed
        self.grid_size = config.get('grid_size', 5)
        self.n_actions = self.grid_size * self.grid_size

        # Create worlds
        self.worlds = [SwarmWaypointWorld(config) for _ in range(n_worlds)]

        # Total number of slots
        num_envs = n_worlds * self.n_drones

        obs_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(SwarmWaypointWorld.OBS_DIM,), dtype=np.float64
        )
        act_space = spaces.Discrete(self.n_actions)

        super().__init__(num_envs, obs_space, act_space)

        # Storage
        self._actions = None
        self._prev_coverage = np.zeros(n_worlds)
        self._prev_survivors = np.zeros(n_worlds, dtype=np.int32)

        # Reset
        for w_idx, world in enumerate(self.worlds):
            world.reset(seed=seed + w_idx)

    def _slot_to_world_drone(self, slot: int) -> Tuple[int, int]:
        """Map slot to (world_index, drone_index)."""
        return slot // self.n_drones, slot % self.n_drones

    def reset(self) -> np.ndarray:
        """Reset all worlds."""
        obs = np.zeros((self.num_envs, SwarmWaypointWorld.OBS_DIM), dtype=np.float64)
        for w_idx, world in enumerate(self.worlds):
            world.reset(seed=self.base_seed + w_idx)
            self._prev_coverage[w_idx] = 0.0
            self._prev_survivors[w_idx] = 0
            for d_idx in range(self.n_drones):
                slot = w_idx * self.n_drones + d_idx
                obs[slot] = world.get_drone_obs(d_idx)
        return obs

    def step_async(self, actions: np.ndarray):
        """Store actions."""
        self._actions = actions.copy()

    def step_wait(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Dict]]:
        """Advance all worlds."""
        obs = np.zeros((self.num_envs, SwarmWaypointWorld.OBS_DIM), dtype=np.float64)
        rewards = np.zeros(self.num_envs, dtype=np.float64)
        dones = np.zeros(self.num_envs, dtype=bool)
        infos = [{} for _ in range(self.num_envs)]

        for w_idx, world in enumerate(self.worlds):
            base_slot = w_idx * self.n_drones

            # Gather actions for this world
            world_actions = self._actions[base_slot:base_slot + self.n_drones]

            # Store previous state for reward computation
            prev_coverage = self._prev_coverage[w_idx]
            prev_survivors = self._prev_survivors[w_idx]

            # Apply actions and step
            world.apply_actions(world_actions)
            terminated, truncated = world.step()
            world_done = terminated or truncated
            world_info = world.get_info()

            # Update previous state
            self._prev_coverage[w_idx] = world.grid.get_coverage_ratio()
            self._prev_survivors[w_idx] = np.sum(world.survivors_found)

            # Collect per-drone data
            for d_idx in range(self.n_drones):
                slot = base_slot + d_idx
                drone_obs = world.get_drone_obs(d_idx)
                drone_reward = world.get_drone_reward(d_idx, prev_coverage, prev_survivors)

                # Terminal bonuses/penalties
                if world.nfz_violations[d_idx]:
                    drone_reward -= 100.0
                if np.all(world.survivors_found):
                    drone_reward += 50.0 / self.n_drones

                obs[slot] = drone_obs
                rewards[slot] = drone_reward
                dones[slot] = world_done

                infos[slot] = {
                    **world_info,
                    'drone_idx': d_idx,
                    'TimeLimit.truncated': truncated and not terminated,
                }

            # Auto-reset
            if world_done:
                for d_idx in range(self.n_drones):
                    slot = base_slot + d_idx
                    infos[slot]['terminal_observation'] = obs[slot].copy()

                self.base_seed += self.n_worlds
                world.reset(seed=self.base_seed + w_idx)
                self._prev_coverage[w_idx] = 0.0
                self._prev_survivors[w_idx] = 0

                for d_idx in range(self.n_drones):
                    slot = base_slot + d_idx
                    obs[slot] = world.get_drone_obs(d_idx)

        return obs, rewards, dones, infos

    def close(self):
        pass

    def get_attr(self, attr_name, indices=None):
        if indices is None:
            indices = range(self.num_envs)
        results = []
        for i in indices:
            w_idx, _ = self._slot_to_world_drone(i)
            results.append(getattr(self.worlds[w_idx], attr_name, None))
        return results

    def set_attr(self, attr_name, value, indices=None):
        if indices is None:
            indices = range(self.num_envs)
        for i in indices:
            w_idx, _ = self._slot_to_world_drone(i)
            setattr(self.worlds[w_idx], attr_name, value)

    def env_method(self, method_name, *method_args, indices=None, **method_kwargs):
        if indices is None:
            indices = range(self.num_envs)
        results = []
        for i in indices:
            w_idx, _ = self._slot_to_world_drone(i)
            method = getattr(self.worlds[w_idx], method_name)
            results.append(method(*method_args, **method_kwargs))
        return results

    def env_is_wrapped(self, wrapper_class, indices=None):
        if indices is None:
            indices = range(self.num_envs)
        return [False for _ in indices]

    def seed(self, seed=None):
        if seed is not None:
            self.base_seed = seed
            for w_idx, world in enumerate(self.worlds):
                world.reset(seed=seed + w_idx)

    def get_images(self):
        raise NotImplementedError

    @property
    def unwrapped(self):
        return self

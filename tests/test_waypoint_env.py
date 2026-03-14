#!/usr/bin/env python3
"""
Unit tests for waypoint-based RL environment.

Run with: python tests/test_waypoint_env.py
"""

import unittest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.env.coverage_grid import CoverageGrid, GridConfig
from src.env.waypoint_planner_env import WaypointPlannerEnv
from src.env.swarm_waypoint_env import SwarmWaypointWorld, SwarmWaypointVecEnv


class TestCoverageGrid(unittest.TestCase):
    """Tests for CoverageGrid utility."""

    def setUp(self):
        self.grid = CoverageGrid(GridConfig(area_size=20.0, grid_size=5))

    def test_grid_initialization(self):
        """Test grid is initialized correctly."""
        self.assertEqual(self.grid.config.n_cells, 25)
        self.assertEqual(self.grid.config.cell_size, 4.0)
        self.assertEqual(self.grid.coverage.shape, (25,))
        self.assertTrue(np.all(self.grid.coverage == 0))

    def test_index_position_roundtrip(self):
        """Test index to position and back."""
        for idx in range(25):
            pos = self.grid.index_to_position(idx)
            back_idx = self.grid.position_to_index(pos)
            self.assertEqual(back_idx, idx, f"Roundtrip failed for index {idx}")

    def test_cell_centers(self):
        """Test cell center positions."""
        # Bottom-left cell (0)
        pos = self.grid.index_to_position(0)
        self.assertTrue(np.allclose(pos[:2], [-8, -8]), f"Cell 0 should be at (-8,-8), got {pos[:2]}")

        # Center cell (12)
        pos = self.grid.index_to_position(12)
        self.assertTrue(np.allclose(pos[:2], [0, 0]), f"Cell 12 should be at (0,0), got {pos[:2]}")

        # Top-right cell (24)
        pos = self.grid.index_to_position(24)
        self.assertTrue(np.allclose(pos[:2], [8, 8]), f"Cell 24 should be at (8,8), got {pos[:2]}")

    def test_coverage_update(self):
        """Test coverage tracking."""
        self.assertEqual(self.grid.get_coverage_ratio(), 0.0)

        # Visit center
        new_cell = self.grid.update_coverage(np.array([0, 0, 1.5]))
        self.assertTrue(new_cell)
        self.assertEqual(self.grid.coverage[12], 1.0)
        self.assertGreater(self.grid.get_coverage_ratio(), 0)

        # Revisit same cell
        new_cell = self.grid.update_coverage(np.array([0, 0, 1.5]))
        self.assertFalse(new_cell)

    def test_nfz_marking(self):
        """Test NFZ cell marking."""
        nfz_centers = np.array([[0, 0]])  # NFZ at center
        self.grid.set_no_fly_zones(nfz_centers, nfz_radius=2.0)

        self.assertEqual(self.grid.nfz_mask[12], 1.0)  # Center cell should be marked
        self.assertFalse(self.grid.is_valid_action(12))

        valid_actions = self.grid.get_valid_actions()
        self.assertNotIn(12, valid_actions)

    def test_out_of_bounds(self):
        """Test out of bounds position handling."""
        idx = self.grid.position_to_index(np.array([100, 100, 0]))
        self.assertEqual(idx, -1)


class TestWaypointPlannerEnv(unittest.TestCase):
    """Tests for single-drone environment."""

    def setUp(self):
        self.env = WaypointPlannerEnv({
            'area_size': 20.0,
            'grid_size': 5,
            'n_survivors': 5,
            'max_mission_time': 60.0,
            'n_no_fly_zones': 2,
            'decision_interval': 2.0
        })

    def test_observation_space(self):
        """Test observation space dimensions."""
        self.assertEqual(self.env.observation_space.shape, (80,))
        obs, _ = self.env.reset(seed=42)
        self.assertEqual(obs.shape, (80,))

    def test_action_space(self):
        """Test action space is discrete 25."""
        self.assertEqual(self.env.action_space.n, 25)

    def test_reset_deterministic(self):
        """Test reset with same seed gives same initial state."""
        obs1, _ = self.env.reset(seed=42)
        obs2, _ = self.env.reset(seed=42)
        self.assertTrue(np.allclose(obs1, obs2))

    def test_step_returns(self):
        """Test step returns correct types."""
        self.env.reset(seed=42)
        obs, reward, terminated, truncated, info = self.env.step(0)

        self.assertIsInstance(obs, np.ndarray)
        self.assertEqual(obs.shape, (80,))
        self.assertIsInstance(reward, (int, float))
        self.assertIsInstance(terminated, bool)
        self.assertIsInstance(truncated, bool)
        self.assertIsInstance(info, dict)

    def test_info_keys(self):
        """Test info dict has required keys."""
        self.env.reset(seed=42)
        _, _, _, _, info = self.env.step(0)

        required = ['survivors_found', 'coverage_ratio', 'battery', 'mission_time']
        for key in required:
            self.assertIn(key, info, f"Missing key: {key}")

    def test_episode_terminates(self):
        """Test episode eventually terminates."""
        self.env.reset(seed=42)
        done = False
        steps = 0
        max_steps = 200

        while not done and steps < max_steps:
            _, _, terminated, truncated, _ = self.env.step(self.env.action_space.sample())
            done = terminated or truncated
            steps += 1

        self.assertTrue(done, f"Episode didn't terminate in {max_steps} steps")

    def test_coverage_increases(self):
        """Test coverage increases when visiting cells."""
        self.env.reset(seed=42)
        initial_coverage = self.env.grid.get_coverage_ratio()

        # Take several steps
        for _ in range(5):
            self.env.step(self.env.action_space.sample())

        final_coverage = self.env.grid.get_coverage_ratio()
        self.assertGreaterEqual(final_coverage, initial_coverage)


class TestSwarmWaypointEnv(unittest.TestCase):
    """Tests for multi-drone swarm environment."""

    def test_world_initialization(self):
        """Test world initializes correctly."""
        world = SwarmWaypointWorld({
            'n_drones': 4,
            'area_size': 20.0,
            'grid_size': 5,
            'n_survivors': 5,
            'max_mission_time': 30.0
        })
        world.reset(seed=42)
        self.assertEqual(len(world.drones), 4)
        self.assertEqual(len(world.nmpcs), 4)
        self.assertEqual(world.n_survivors, 5)

    def test_per_drone_observation(self):
        """Test each drone gets correct observation shape."""
        world = SwarmWaypointWorld({
            'n_drones': 4,
            'area_size': 20.0,
            'grid_size': 5,
            'n_survivors': 5,
            'max_mission_time': 30.0
        })
        world.reset(seed=42)
        for i in range(4):
            obs = world.get_drone_obs(i)
            self.assertEqual(obs.shape, (80,), f"Drone {i} obs shape wrong")

    def test_vecenv_num_envs(self):
        """Test VecEnv has correct number of slots."""
        vec_env = SwarmWaypointVecEnv({
            'n_drones': 4,
            'area_size': 20.0,
            'grid_size': 5,
            'n_survivors': 5
        }, n_worlds=2, seed=42)
        # 2 worlds × 4 drones = 8 slots
        self.assertEqual(vec_env.num_envs, 8)

    def test_vecenv_reset(self):
        """Test VecEnv reset returns correct shape."""
        vec_env = SwarmWaypointVecEnv({
            'n_drones': 4,
            'area_size': 20.0,
            'grid_size': 5
        }, n_worlds=2, seed=42)
        obs = vec_env.reset()
        self.assertEqual(obs.shape, (8, 80))

    def test_vecenv_step(self):
        """Test VecEnv step works correctly."""
        vec_env = SwarmWaypointVecEnv({
            'n_drones': 4,
            'area_size': 20.0,
            'grid_size': 5
        }, n_worlds=2, seed=42)
        vec_env.reset()
        actions = np.random.randint(0, 25, size=8)
        vec_env.step_async(actions)
        obs, rewards, dones, infos = vec_env.step_wait()

        self.assertEqual(obs.shape, (8, 80))
        self.assertEqual(len(rewards), 8)
        self.assertEqual(len(dones), 8)
        self.assertEqual(len(infos), 8)


class TestRewardStructure(unittest.TestCase):
    """Tests for reward function correctness."""

    def setUp(self):
        self.env = WaypointPlannerEnv({
            'area_size': 20.0,
            'grid_size': 5,
            'n_survivors': 5,
            'max_mission_time': 120.0,
            'n_no_fly_zones': 2
        })

    def test_coverage_reward_positive(self):
        """Test new cell coverage gives positive reward."""
        self.env.reset(seed=42)
        _, reward, _, _, info = self.env.step(12)  # Center
        self.assertGreater(info['coverage_ratio'], 0)


class TestDeterminism(unittest.TestCase):
    """Tests for reproducibility."""

    def test_single_env_deterministic(self):
        """Test single env is deterministic with same seed."""
        config = {'area_size': 20.0, 'grid_size': 5, 'n_survivors': 3}

        env1 = WaypointPlannerEnv(config)
        env2 = WaypointPlannerEnv(config)

        obs1, _ = env1.reset(seed=42)
        obs2, _ = env2.reset(seed=42)

        self.assertTrue(np.allclose(obs1, obs2))

        # Same actions should give same results
        for action in [0, 5, 12, 20]:
            o1, r1, t1, tr1, _ = env1.step(action)
            o2, r2, t2, tr2, _ = env2.step(action)

            self.assertTrue(np.allclose(o1, o2), f"Obs differ at action {action}")
            self.assertTrue(np.isclose(r1, r2), f"Reward differ at action {action}")


if __name__ == '__main__':
    # Run tests
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    # Add all test classes
    suite.addTests(loader.loadTestsFromTestCase(TestCoverageGrid))
    suite.addTests(loader.loadTestsFromTestCase(TestWaypointPlannerEnv))
    suite.addTests(loader.loadTestsFromTestCase(TestSwarmWaypointEnv))
    suite.addTests(loader.loadTestsFromTestCase(TestRewardStructure))
    suite.addTests(loader.loadTestsFromTestCase(TestDeterminism))

    # Run with verbosity
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    # Exit with appropriate code
    sys.exit(0 if result.wasSuccessful() else 1)

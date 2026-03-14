#!/usr/bin/env python3
"""
Scalability study: compare 1, 2, 4, 8 drones on SAR mission.

Tests how swarm size affects coverage, survivor detection, and mission time.
Uses the swarm waypoint environment with parameter-shared PPO.

Usage:
    python scripts/run_scalability_study.py --mode baselines
    python scripts/run_scalability_study.py --mode train --timesteps 500000
    python scripts/run_scalability_study.py --mode eval
"""

import sys
import os
import argparse
import json
import time
import yaml
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))


DRONE_COUNTS = [1, 2, 4, 8]


def create_config(n_drones, base_config_path='configs/waypoint_single.yaml'):
    """Create config for given drone count."""
    with open(base_config_path) as f:
        cfg = yaml.safe_load(f)

    env_cfg = cfg['env']
    env_cfg['n_drones'] = n_drones
    if 'rewards' in cfg:
        env_cfg['rewards'] = cfg['rewards']
    return env_cfg


def evaluate_swarm_baseline(env_cfg, baseline, n_drones, seed=42, n_episodes=30):
    """Evaluate baseline with n drones."""
    if n_drones == 1:
        from src.env.waypoint_planner_env import WaypointPlannerEnv
        from scripts.train_waypoint import evaluate_baseline
        return evaluate_baseline(env_cfg, baseline, seed, n_episodes)
    else:
        from src.env.swarm_waypoint_env import SwarmWaypointWorld
        import time as _time

        rewards = []
        coverage = []
        survivors = []
        mission_times = []
        episode_times = []

        grid_size = env_cfg.get('grid_size', 5)
        n_cells = grid_size * grid_size

        for ep in range(n_episodes):
            world = SwarmWaypointWorld({**env_cfg, 'n_drones': n_drones})
            world.reset(seed=seed + ep)

            total_r = 0
            done = False
            ep_start = _time.perf_counter()
            step_count = 0

            # Pre-compute lawnmower sequences per drone (quadrant-based)
            if baseline == 'lawnmower':
                # Each drone gets a quadrant
                seqs = _quadrant_lawnmower(n_drones, grid_size)
                seq_idxs = [0] * n_drones
            elif baseline == 'frontier':
                pass  # Computed dynamically
            elif baseline == 'greedy':
                visited = set()

            while not done:
                actions = np.zeros(n_drones, dtype=np.int32)

                for d in range(n_drones):
                    if baseline == 'random':
                        actions[d] = np.random.randint(0, n_cells)
                    elif baseline == 'lawnmower':
                        seq = seqs[d]
                        actions[d] = seq[seq_idxs[d] % len(seq)]
                        seq_idxs[d] += 1
                    elif baseline == 'greedy':
                        pos = world.drones[d].position
                        best = 0
                        best_dist = float('inf')
                        for i in range(n_cells):
                            if i in visited:
                                continue
                            cp = world.grid.index_to_position(i)
                            dist = np.linalg.norm(pos[:2] - cp[:2])
                            if dist < best_dist:
                                best_dist = dist
                                best = i
                        actions[d] = best
                        visited.add(best)
                    elif baseline == 'frontier':
                        cmap = world.grid.get_coverage_map()
                        nmap = world.grid.get_nfz_map()
                        pos = world.drones[d].position

                        frontiers = []
                        for i in range(n_cells):
                            if cmap[i] > 0.5 or nmap[i] > 0.5:
                                continue
                            r_i, c_i = i // grid_size, i % grid_size
                            for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                                nr, nc = r_i+dr, c_i+dc
                                if 0 <= nr < grid_size and 0 <= nc < grid_size:
                                    if cmap[nr*grid_size+nc] > 0.5:
                                        frontiers.append(i)
                                        break

                        if not frontiers:
                            unv = [i for i in range(n_cells) if cmap[i] < 0.5 and nmap[i] < 0.5]
                            frontiers = unv if unv else list(range(n_cells))

                        best = frontiers[0]
                        best_dist = float('inf')
                        for i in frontiers:
                            cp = world.grid.index_to_position(i)
                            dist = np.linalg.norm(pos[:2] - cp[:2])
                            if dist < best_dist:
                                best_dist = dist
                                best = i
                        actions[d] = best

                prev_cov = world.grid.get_coverage_ratio()
                prev_surv = int(np.sum(world.survivors_found))

                world.apply_actions(actions)
                terminated, truncated = world.step()
                done = terminated or truncated
                step_count += 1

                # Approximate reward
                new_cov = world.grid.get_coverage_ratio()
                n_valid = world.grid.config.n_cells - np.sum(world.grid.nfz_mask > 0.5)
                new_cells = (new_cov - prev_cov) * n_valid
                new_surv = int(np.sum(world.survivors_found)) - prev_surv
                total_r += 5.0 * new_cells + 20.0 * new_surv - 0.05

            ep_time = _time.perf_counter() - ep_start
            info = world.get_info()
            rewards.append(total_r)
            coverage.append(info['coverage_ratio'])
            survivors.append(info['survivors_found'])
            mission_times.append(info['mission_time'])
            episode_times.append(ep_time)

        return {
            'baseline': baseline,
            'n_drones': n_drones,
            'reward_mean': float(np.mean(rewards)),
            'reward_std': float(np.std(rewards)),
            'coverage_mean': float(np.mean(coverage)),
            'coverage_std': float(np.std(coverage)),
            'survivors_mean': float(np.mean(survivors)),
            'survivors_std': float(np.std(survivors)),
            'mission_time_mean': float(np.mean(mission_times)),
            'time_per_episode_mean': float(np.mean(episode_times)),
        }


def _quadrant_lawnmower(n_drones, grid_size):
    """Assign quadrant-based lawnmower sequences to drones."""
    all_cells = list(range(grid_size * grid_size))
    seqs = []
    mid = grid_size // 2

    if n_drones == 1:
        seq = []
        for row in range(grid_size):
            if row % 2 == 0:
                seq.extend(range(row * grid_size, (row + 1) * grid_size))
            else:
                seq.extend(range((row + 1) * grid_size - 1, row * grid_size - 1, -1))
        return [seq]

    # Split into quadrants
    quadrants = [[] for _ in range(min(n_drones, 4))]
    for idx in all_cells:
        row, col = idx // grid_size, idx % grid_size
        if n_drones >= 4:
            q = (0 if row < mid else 2) + (0 if col < mid else 1)
        elif n_drones == 2:
            q = 0 if col < mid else 1
        else:
            q = 0
        quadrants[q % len(quadrants)].append(idx)

    for q in range(min(n_drones, 4)):
        seqs.append(quadrants[q])

    # If more than 4 drones, wrap around
    while len(seqs) < n_drones:
        seqs.append(seqs[len(seqs) % 4].copy())

    return seqs


def run_scalability(output_dir, baseline='frontier', n_episodes=30):
    """Run scalability study across drone counts."""
    print(f"\n{'='*60}")
    print(f"  Scalability Study: {DRONE_COUNTS} drones")
    print(f"  Baseline: {baseline}")
    print(f"{'='*60}\n")

    os.makedirs(output_dir, exist_ok=True)
    results = {}

    for n in DRONE_COUNTS:
        print(f"  Testing {n} drone(s)...")
        env_cfg = create_config(n)

        t0 = time.time()
        res = evaluate_swarm_baseline(env_cfg, baseline, n, n_episodes=n_episodes)
        elapsed = time.time() - t0

        results[str(n)] = res
        print(f"    Coverage: {res['coverage_mean']*100:.1f}%, "
              f"Survivors: {res['survivors_mean']:.1f}, "
              f"Mission time: {res.get('mission_time_mean', 0):.0f}s "
              f"(eval: {elapsed:.0f}s)")

    # Save
    results_path = os.path.join(output_dir, 'scalability_results.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\n  Results saved to {results_path}")
    return results


def main():
    parser = argparse.ArgumentParser(description='Scalability study')
    parser.add_argument('--baseline', type=str, default='frontier',
                        choices=['random', 'lawnmower', 'greedy', 'frontier'])
    parser.add_argument('--output-dir', type=str, default='results/ablation_study')
    parser.add_argument('--n-episodes', type=int, default=30)
    args = parser.parse_args()

    run_scalability(args.output_dir, args.baseline, args.n_episodes)


if __name__ == '__main__':
    main()

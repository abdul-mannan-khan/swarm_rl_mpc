#!/usr/bin/env python3
"""
Evaluation script for waypoint-based coverage planning.

Evaluates trained models and baselines, generates metrics and visualizations.

Features:
  - Load and evaluate trained PPO/DQN models
  - Compare against baselines (random, lawnmower, greedy)
  - Generate coverage plots and trajectory visualizations
  - Statistical comparison with confidence intervals
"""

import sys
import os
import argparse
import json
import yaml
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from stable_baselines3 import PPO, DQN
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from src.env.waypoint_planner_env import WaypointPlannerEnv
from src.env.swarm_waypoint_env import SwarmWaypointWorld, SwarmWaypointVecEnv


def make_env(config: dict, seed: int = 0):
    """Create single-drone environment."""
    env = WaypointPlannerEnv(config)
    env.reset(seed=seed)
    return env


def evaluate_model(model, env, n_episodes: int = 50, deterministic: bool = True) -> Dict:
    """Evaluate a trained model."""
    rewards = []
    coverage = []
    survivors = []
    steps = []
    trajectories = []

    for ep in range(n_episodes):
        obs, info = env.reset(seed=ep)
        total_r = 0
        done = False
        episode_traj = [env.quad.position.copy()]
        step_count = 0

        while not done:
            action, _ = model.predict(obs, deterministic=deterministic)
            obs, r, terminated, truncated, info = env.step(action)
            total_r += r
            done = terminated or truncated
            step_count += 1
            episode_traj.append(env.quad.position.copy())

        rewards.append(total_r)
        coverage.append(info['coverage_ratio'])
        survivors.append(info['survivors_found'])
        steps.append(step_count)
        trajectories.append(np.array(episode_traj))

    return {
        'reward_mean': float(np.mean(rewards)),
        'reward_std': float(np.std(rewards)),
        'reward_ci95': float(1.96 * np.std(rewards) / np.sqrt(n_episodes)),
        'coverage_mean': float(np.mean(coverage)),
        'coverage_std': float(np.std(coverage)),
        'coverage_ci95': float(1.96 * np.std(coverage) / np.sqrt(n_episodes)),
        'survivors_mean': float(np.mean(survivors)),
        'survivors_std': float(np.std(survivors)),
        'steps_mean': float(np.mean(steps)),
        'steps_std': float(np.std(steps)),
        'trajectories': trajectories,
        'raw_coverage': coverage,
        'raw_rewards': rewards,
    }


def evaluate_baseline(env, baseline: str, n_episodes: int = 50) -> Dict:
    """Evaluate a baseline policy."""
    grid_size = env.grid_size
    n_cells = grid_size * grid_size

    rewards = []
    coverage = []
    survivors = []
    steps = []
    trajectories = []

    for ep in range(n_episodes):
        obs, info = env.reset(seed=ep)
        total_r = 0
        done = False
        episode_traj = [env.quad.position.copy()]
        step_count = 0

        # Lawnmower sequence
        if baseline == 'lawnmower':
            lawnmower_seq = []
            for row in range(grid_size):
                if row % 2 == 0:
                    lawnmower_seq.extend(range(row * grid_size, (row + 1) * grid_size))
                else:
                    lawnmower_seq.extend(range((row + 1) * grid_size - 1, row * grid_size - 1, -1))
            seq_idx = 0

        visited = set()

        while not done:
            if baseline == 'random':
                action = np.random.randint(0, n_cells)
            elif baseline == 'lawnmower':
                action = lawnmower_seq[seq_idx % len(lawnmower_seq)]
                seq_idx += 1
            elif baseline == 'greedy':
                pos = env.quad.position
                best_action = 0
                best_dist = float('inf')
                for i in range(n_cells):
                    if i in visited:
                        continue
                    if env.grid.nfz_mask[i] > 0.5:
                        continue
                    cell_pos = env.grid.index_to_position(i)
                    dist = np.linalg.norm(pos[:2] - cell_pos[:2])
                    if dist < best_dist:
                        best_dist = dist
                        best_action = i
                action = best_action
                visited.add(action)
            else:
                action = 0

            obs, r, terminated, truncated, info = env.step(action)
            total_r += r
            done = terminated or truncated
            step_count += 1
            episode_traj.append(env.quad.position.copy())

        rewards.append(total_r)
        coverage.append(info['coverage_ratio'])
        survivors.append(info['survivors_found'])
        steps.append(step_count)
        trajectories.append(np.array(episode_traj))

    return {
        'baseline': baseline,
        'reward_mean': float(np.mean(rewards)),
        'reward_std': float(np.std(rewards)),
        'reward_ci95': float(1.96 * np.std(rewards) / np.sqrt(n_episodes)),
        'coverage_mean': float(np.mean(coverage)),
        'coverage_std': float(np.std(coverage)),
        'coverage_ci95': float(1.96 * np.std(coverage) / np.sqrt(n_episodes)),
        'survivors_mean': float(np.mean(survivors)),
        'survivors_std': float(np.std(survivors)),
        'steps_mean': float(np.mean(steps)),
        'steps_std': float(np.std(steps)),
        'trajectories': trajectories,
        'raw_coverage': coverage,
        'raw_rewards': rewards,
    }


def plot_coverage_comparison(results: Dict, save_path: str):
    """Plot coverage comparison bar chart."""
    methods = list(results.keys())
    coverage_means = [results[m]['coverage_mean'] * 100 for m in methods]
    coverage_cis = [results[m].get('coverage_ci95', results[m]['coverage_std']) * 100 for m in methods]

    fig, ax = plt.subplots(figsize=(10, 6))

    colors = ['#2ecc71' if 'ppo' in m.lower() or 'dqn' in m.lower() else '#3498db' for m in methods]
    bars = ax.bar(methods, coverage_means, yerr=coverage_cis, capsize=5, color=colors, alpha=0.8)

    ax.set_ylabel('Coverage (%)', fontsize=12)
    ax.set_xlabel('Method', fontsize=12)
    ax.set_title('Coverage Comparison: RL vs Baselines', fontsize=14)
    ax.set_ylim(0, 105)

    for bar, mean in zip(bars, coverage_means):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                f'{mean:.1f}%', ha='center', va='bottom', fontsize=10)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved coverage comparison: {save_path}")


def plot_trajectory(trajectory: np.ndarray, nfz_centers: np.ndarray, nfz_radius: float,
                    area_size: float, grid_size: int, save_path: str, title: str = "Trajectory"):
    """Plot a single trajectory with NFZs and grid overlay."""
    fig, ax = plt.subplots(figsize=(8, 8))

    half = area_size / 2

    # Grid lines
    cell_size = area_size / grid_size
    for i in range(grid_size + 1):
        x = -half + i * cell_size
        ax.axvline(x, color='lightgray', linewidth=0.5, alpha=0.5)
        ax.axhline(x, color='lightgray', linewidth=0.5, alpha=0.5)

    # NFZs
    for nfz in nfz_centers:
        circle = plt.Circle(nfz, nfz_radius, color='red', alpha=0.3, label='NFZ')
        ax.add_patch(circle)
        buffer = plt.Circle(nfz, nfz_radius * 2, color='orange', alpha=0.1, fill=False, linestyle='--')
        ax.add_patch(buffer)

    # Trajectory
    ax.plot(trajectory[:, 0], trajectory[:, 1], 'b-', linewidth=1.5, alpha=0.7, label='Trajectory')
    ax.scatter(trajectory[0, 0], trajectory[0, 1], c='green', s=100, marker='o', label='Start', zorder=5)
    ax.scatter(trajectory[-1, 0], trajectory[-1, 1], c='purple', s=100, marker='s', label='End', zorder=5)

    ax.set_xlim(-half - 1, half + 1)
    ax.set_ylim(-half - 1, half + 1)
    ax.set_aspect('equal')
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_title(title)
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_learning_curve(log_path: str, save_path: str):
    """Plot learning curve from evaluations.npz."""
    eval_path = os.path.join(log_path, 'evaluations.npz')
    if not os.path.exists(eval_path):
        print(f"  No evaluation log found at {eval_path}")
        return

    data = np.load(eval_path)
    timesteps = data['timesteps']
    results = data['results']

    mean_rewards = np.mean(results, axis=1)
    std_rewards = np.std(results, axis=1)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(timesteps, mean_rewards, 'b-', linewidth=2, label='Mean Reward')
    ax.fill_between(timesteps, mean_rewards - std_rewards, mean_rewards + std_rewards,
                    alpha=0.3, color='blue')

    ax.set_xlabel('Timesteps', fontsize=12)
    ax.set_ylabel('Evaluation Reward', fontsize=12)
    ax.set_title('Learning Curve', fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved learning curve: {save_path}")


def run_statistical_test(results: Dict) -> Dict:
    """Run statistical comparisons between methods."""
    from scipy import stats

    methods = list(results.keys())
    comparisons = {}

    # Find the best RL method
    rl_methods = [m for m in methods if 'ppo' in m.lower() or 'dqn' in m.lower()]
    baseline_methods = [m for m in methods if m not in rl_methods]

    if not rl_methods or not baseline_methods:
        return {}

    best_rl = max(rl_methods, key=lambda m: results[m]['coverage_mean'])

    for baseline in baseline_methods:
        rl_coverage = results[best_rl]['raw_coverage']
        baseline_coverage = results[baseline]['raw_coverage']

        # Welch's t-test
        t_stat, p_value = stats.ttest_ind(rl_coverage, baseline_coverage, equal_var=False)

        comparisons[f'{best_rl}_vs_{baseline}'] = {
            't_statistic': float(t_stat),
            'p_value': float(p_value),
            'significant': p_value < 0.05,
            'rl_better': np.mean(rl_coverage) > np.mean(baseline_coverage),
        }

    return comparisons


def main():
    parser = argparse.ArgumentParser(description='Evaluate waypoint planning models')
    parser.add_argument('--config', type=str, default='configs/waypoint_single.yaml')
    parser.add_argument('--model-path', type=str, default=None,
                        help='Path to trained model (e.g., models/waypoint/ppo_seed_42/ppo_final.zip)')
    parser.add_argument('--method', type=str, default='ppo', choices=['ppo', 'dqn'])
    parser.add_argument('--n-episodes', type=int, default=50)
    parser.add_argument('--output-dir', type=str, default='results/waypoint')
    parser.add_argument('--baselines-only', action='store_true')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    env_cfg = cfg['env']
    os.makedirs(args.output_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  Waypoint Planning Evaluation")
    print(f"{'='*60}\n")

    # Create environment
    env = make_env(env_cfg, seed=args.seed)

    all_results = {}

    # Evaluate baselines
    print("Evaluating baselines...")
    for baseline in ['random', 'lawnmower', 'greedy']:
        print(f"  {baseline}...")
        results = evaluate_baseline(env, baseline, args.n_episodes)
        all_results[baseline] = results
        print(f"    Coverage: {results['coverage_mean']*100:.1f}% +/- {results['coverage_std']*100:.1f}%")
        print(f"    Survivors: {results['survivors_mean']:.1f} +/- {results['survivors_std']:.1f}")

    # Evaluate trained model
    if not args.baselines_only and args.model_path:
        print(f"\nEvaluating trained model: {args.model_path}")

        # Load model and vecnorm
        model_dir = os.path.dirname(args.model_path)
        vecnorm_path = os.path.join(model_dir, f'{args.method}_vecnorm.pkl')

        if os.path.exists(vecnorm_path):
            # Create vectorized env for normalized observations
            vec_env = DummyVecEnv([lambda: WaypointPlannerEnv(env_cfg)])
            vec_env = VecNormalize.load(vecnorm_path, vec_env)
            vec_env.training = False
            vec_env.norm_reward = False

        ModelClass = {'ppo': PPO, 'dqn': DQN}[args.method]
        model = ModelClass.load(args.model_path, device='cpu')

        # Evaluate
        results = evaluate_model(model, env, args.n_episodes)
        all_results[f'{args.method}_trained'] = results
        print(f"  Coverage: {results['coverage_mean']*100:.1f}% +/- {results['coverage_std']*100:.1f}%")
        print(f"  Survivors: {results['survivors_mean']:.1f} +/- {results['survivors_std']:.1f}")

        # Plot trajectory example
        if results['trajectories']:
            traj = results['trajectories'][0]
            plot_trajectory(
                traj, env.no_fly_zones, env.nfz_radius,
                env.area_size, env.grid_size,
                os.path.join(args.output_dir, f'{args.method}_trajectory.png'),
                title=f'{args.method.upper()} Trained Policy'
            )

        # Plot learning curve
        log_path = os.path.join(model_dir, 'logs')
        if os.path.exists(log_path):
            plot_learning_curve(log_path, os.path.join(args.output_dir, f'{args.method}_learning_curve.png'))

    # Plot comparisons
    plot_coverage_comparison(all_results, os.path.join(args.output_dir, 'coverage_comparison.png'))

    # Statistical tests
    if len(all_results) > 1:
        print("\nStatistical comparisons:")
        comparisons = run_statistical_test(all_results)
        for comp, stats in comparisons.items():
            sig = "***" if stats['significant'] else ""
            better = "RL better" if stats['rl_better'] else "Baseline better"
            print(f"  {comp}: p={stats['p_value']:.4f} {sig} ({better})")
        all_results['statistical_tests'] = comparisons

    # Save results
    results_path = os.path.join(args.output_dir, 'evaluation_results.json')

    # Remove non-serializable items
    serializable_results = {}
    for method, data in all_results.items():
        if isinstance(data, dict):
            serializable_results[method] = {
                k: v for k, v in data.items()
                if k not in ['trajectories', 'raw_coverage', 'raw_rewards']
            }
        else:
            serializable_results[method] = data

    with open(results_path, 'w') as f:
        json.dump(serializable_results, f, indent=2)

    print(f"\nResults saved to {results_path}")
    print(f"Figures saved to {args.output_dir}/")


if __name__ == '__main__':
    main()

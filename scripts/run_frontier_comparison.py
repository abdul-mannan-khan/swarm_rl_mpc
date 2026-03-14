#!/usr/bin/env python3
"""
Frontier comparison experiment for Algorithm-Informed RL with Dynamic NFZ.

3-way comparison:
  1. Naive RL (no frontier bonus, no dynamic NFZ)
  2. Frontier-Informed RL (frontier_bonus=3.0, static NFZ)
  3. Frontier-Informed RL + Dynamic NFZ (frontier_bonus=3.0, dynamic NFZ)

Each model is evaluated in both static and dynamic scenarios.
Frontier baseline is also evaluated in both for reference.

Phases:
  --phase train   : Train 3 models (1 seed × 500k steps each)
  --phase eval    : Evaluate all models + frontier baseline in both scenarios
  --phase stats   : Statistical analysis (Welch's t, Cohen's d, 95% CI)
  --phase all     : Run all phases

Usage:
    python scripts/run_frontier_comparison.py --phase train
    python scripts/run_frontier_comparison.py --phase eval
    python scripts/run_frontier_comparison.py --phase stats
    python scripts/run_frontier_comparison.py --phase all
"""

import sys
import os
import argparse
import json
import time
import yaml
import numpy as np
from datetime import datetime
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))


# Model configurations for training
MODEL_CONFIGS = {
    'naive_rl': 'configs/waypoint_single_runpod.yaml',
    'frontier_informed': 'configs/waypoint_frontier_informed.yaml',
    'frontier_dynamic': 'configs/waypoint_frontier_dynamic.yaml',
}

# Evaluation scenarios (override env params at eval time)
EVAL_SCENARIOS = {
    'static': {'dynamic_nfz': False},
    'dynamic': {'dynamic_nfz': True, 'nfz_shift_times': [60.0, 120.0], 'nfz_shift_radius': 3.0},
}


def load_config(config_path):
    """Load config and merge rewards into env."""
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    env_cfg = cfg['env']
    if 'rewards' in cfg:
        env_cfg['rewards'] = cfg['rewards']
    return cfg, env_cfg


def evaluate_model_with_timing(model, env_cfg, seed, n_episodes=50):
    """Evaluate a trained model with detailed timing and per-episode values."""
    from src.env.waypoint_planner_env import WaypointPlannerEnv

    env = WaypointPlannerEnv(env_cfg)
    rewards = []
    coverage = []
    survivors = []
    steps_list = []
    episode_times = []
    inference_times = []

    for ep in range(n_episodes):
        obs, info = env.reset(seed=1000 + ep)
        total_r = 0
        done = False
        step_count = 0
        ep_start = time.perf_counter()
        ep_inference_times = []

        while not done:
            t0 = time.perf_counter()
            action, _ = model.predict(obs, deterministic=True)
            ep_inference_times.append(time.perf_counter() - t0)

            obs, r, term, trunc, info = env.step(action)
            total_r += r
            done = term or trunc
            step_count += 1

        ep_time = time.perf_counter() - ep_start
        rewards.append(total_r)
        coverage.append(info['coverage_ratio'])
        survivors.append(info['survivors_found'])
        steps_list.append(step_count)
        episode_times.append(ep_time)
        inference_times.extend(ep_inference_times)

    return {
        'reward_mean': float(np.mean(rewards)),
        'reward_std': float(np.std(rewards)),
        'reward_values': [float(r) for r in rewards],
        'coverage_mean': float(np.mean(coverage)),
        'coverage_std': float(np.std(coverage)),
        'coverage_values': [float(c) for c in coverage],
        'survivors_mean': float(np.mean(survivors)),
        'survivors_std': float(np.std(survivors)),
        'survivors_values': [float(s) for s in survivors],
        'steps_mean': float(np.mean(steps_list)),
        'time_per_episode_mean': float(np.mean(episode_times)),
        'inference_time_mean_ms': float(np.mean(inference_times) * 1000),
        'n_episodes': n_episodes,
    }


def evaluate_frontier_baseline(env_cfg, seed, n_episodes=50):
    """Evaluate frontier baseline (Yamauchi 1997) in the given env config."""
    from src.env.waypoint_planner_env import WaypointPlannerEnv

    env = WaypointPlannerEnv(env_cfg)
    grid_size = env_cfg.get('grid_size', 5)
    n_cells = grid_size * grid_size

    rewards = []
    coverage = []
    survivors = []
    steps_list = []
    episode_times = []

    for ep in range(n_episodes):
        obs, info = env.reset(seed=seed + ep)
        total_r = 0
        done = False
        step_count = 0
        ep_start = time.perf_counter()

        while not done:
            # Frontier-based exploration
            coverage_map = env.grid.get_coverage_map()
            nfz_map = env.grid.get_nfz_map()
            pos = env.quad.position

            frontier_cells = []
            for i in range(n_cells):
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

            if not frontier_cells:
                unvisited = [i for i in range(n_cells)
                             if coverage_map[i] < 0.5 and nfz_map[i] < 0.5]
                frontier_cells = unvisited if unvisited else list(range(n_cells))

            # Pick nearest frontier cell
            best_action = frontier_cells[0]
            best_dist = float('inf')
            for i in frontier_cells:
                cell_pos = env.grid.index_to_position(i)
                dist = np.linalg.norm(pos[:2] - cell_pos[:2])
                if dist < best_dist:
                    best_dist = dist
                    best_action = i

            obs, r, term, trunc, info = env.step(best_action)
            total_r += r
            done = term or trunc
            step_count += 1

        ep_time = time.perf_counter() - ep_start
        rewards.append(total_r)
        coverage.append(info['coverage_ratio'])
        survivors.append(info['survivors_found'])
        steps_list.append(step_count)
        episode_times.append(ep_time)

    return {
        'reward_mean': float(np.mean(rewards)),
        'reward_std': float(np.std(rewards)),
        'reward_values': [float(r) for r in rewards],
        'coverage_mean': float(np.mean(coverage)),
        'coverage_std': float(np.std(coverage)),
        'coverage_values': [float(c) for c in coverage],
        'survivors_mean': float(np.mean(survivors)),
        'survivors_std': float(np.std(survivors)),
        'survivors_values': [float(s) for s in survivors],
        'steps_mean': float(np.mean(steps_list)),
        'time_per_episode_mean': float(np.mean(episode_times)),
        'n_episodes': n_episodes,
    }


def compute_statistical_tests(values_a, values_b, label_a, label_b, metric_name):
    """Compute Welch's t-test, Cohen's d, 95% CI for difference."""
    a = np.array(values_a)
    b = np.array(values_b)

    # Welch's t-test
    t_stat, p_value = stats.ttest_ind(a, b, equal_var=False)

    # Cohen's d
    pooled_std = np.sqrt((np.std(a) ** 2 + np.std(b) ** 2) / 2)
    cohens_d = (np.mean(a) - np.mean(b)) / pooled_std if pooled_std > 0 else 0

    # 95% CI for the difference
    diff = np.mean(a) - np.mean(b)
    se = np.sqrt(np.std(a) ** 2 / len(a) + np.std(b) ** 2 / len(b))
    ci_lower = diff - 1.96 * se
    ci_upper = diff + 1.96 * se

    if abs(cohens_d) < 0.2:
        effect = "negligible"
    elif abs(cohens_d) < 0.5:
        effect = "small"
    elif abs(cohens_d) < 0.8:
        effect = "medium"
    else:
        effect = "large"

    return {
        'metric': metric_name,
        'a_label': label_a,
        'b_label': label_b,
        'a_mean': float(np.mean(a)),
        'a_std': float(np.std(a)),
        'b_mean': float(np.mean(b)),
        'b_std': float(np.std(b)),
        'difference': float(diff),
        'improvement_pct': float(diff / abs(np.mean(b)) * 100) if np.mean(b) != 0 else 0,
        't_statistic': float(t_stat),
        'p_value': float(p_value),
        'significant': p_value < 0.05,
        'cohens_d': float(cohens_d),
        'effect_size': effect,
        'ci_95_lower': float(ci_lower),
        'ci_95_upper': float(ci_upper),
    }


def run_train(output_dir, seed, timesteps):
    """Phase 1: Train 3 models."""
    from scripts.train_waypoint import train_method

    print(f"\n{'#' * 60}")
    print(f"  Phase 1: Training 3 Models")
    print(f"  Seed: {seed}, Steps: {timesteps}")
    print(f"{'#' * 60}\n")

    for model_name, config_path in MODEL_CONFIGS.items():
        cfg, env_cfg = load_config(config_path)
        train_cfg = cfg['training']
        train_cfg['total_timesteps'] = timesteps

        save_dir = os.path.join(output_dir, 'models', f'{model_name}_seed_{seed}')
        model_path = os.path.join(save_dir, 'ppo_final.zip')

        if os.path.exists(model_path):
            print(f"  {model_name}: Already trained, skipping.")
            continue

        print(f"\n  Training {model_name}...")
        t0 = time.time()
        train_method('ppo', env_cfg, train_cfg, save_dir, seed)
        elapsed = time.time() - t0
        print(f"  {model_name} trained in {elapsed:.0f}s")

    print(f"\n  Training complete. Models in {output_dir}/models/")


def run_eval(output_dir, seed, n_episodes):
    """Phase 2: Evaluate all models + frontier baseline in static and dynamic scenarios."""
    from stable_baselines3 import PPO

    print(f"\n{'#' * 60}")
    print(f"  Phase 2: Evaluation ({n_episodes} episodes per scenario)")
    print(f"{'#' * 60}\n")

    eval_dir = os.path.join(output_dir, 'eval')
    os.makedirs(eval_dir, exist_ok=True)
    results = {}

    # Load base env config for eval (from naive_rl config)
    _, base_env_cfg = load_config(MODEL_CONFIGS['naive_rl'])

    for scenario_name, scenario_overrides in EVAL_SCENARIOS.items():
        print(f"\n  === Scenario: {scenario_name} ===\n")
        results[scenario_name] = {}

        # Build env config for this scenario
        eval_env_cfg = base_env_cfg.copy()
        eval_env_cfg.update(scenario_overrides)

        # Evaluate frontier baseline
        print(f"    Evaluating frontier_baseline...")
        t0 = time.time()
        res = evaluate_frontier_baseline(eval_env_cfg, seed, n_episodes)
        elapsed = time.time() - t0
        results[scenario_name]['frontier_baseline'] = res
        print(f"      Reward: {res['reward_mean']:.2f} ± {res['reward_std']:.2f} | "
              f"Coverage: {res['coverage_mean'] * 100:.1f}% | "
              f"Survivors: {res['survivors_mean']:.1f} | Time: {elapsed:.1f}s")

        # Evaluate each trained model
        for model_name in MODEL_CONFIGS:
            model_path = os.path.join(output_dir, 'models', f'{model_name}_seed_{seed}', 'ppo_final.zip')
            if not os.path.exists(model_path):
                print(f"    {model_name}: Model not found, skipping.")
                continue

            print(f"    Evaluating {model_name}...")
            model = PPO.load(model_path, device='cpu')
            t0 = time.time()
            res = evaluate_model_with_timing(model, eval_env_cfg, seed, n_episodes)
            elapsed = time.time() - t0
            results[scenario_name][model_name] = res
            print(f"      Reward: {res['reward_mean']:.2f} ± {res['reward_std']:.2f} | "
                  f"Coverage: {res['coverage_mean'] * 100:.1f}% | "
                  f"Survivors: {res['survivors_mean']:.1f} | Time: {elapsed:.1f}s")

    # Save eval results
    eval_path = os.path.join(eval_dir, 'eval_results.json')
    with open(eval_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n  Evaluation results saved to {eval_path}")

    # Print summary table
    print(f"\n  {'=' * 80}")
    print(f"  EVALUATION SUMMARY")
    print(f"  {'=' * 80}")
    for scenario_name in EVAL_SCENARIOS:
        print(f"\n  Scenario: {scenario_name}")
        print(f"  {'Agent':<25} {'Reward':>12} {'Coverage':>12} {'Survivors':>12}")
        print(f"  {'-' * 25} {'-' * 12} {'-' * 12} {'-' * 12}")
        for agent_name, res in results.get(scenario_name, {}).items():
            print(f"  {agent_name:<25} {res['reward_mean']:>8.2f}±{res['reward_std']:<4.1f}"
                  f" {res['coverage_mean'] * 100:>8.1f}%   "
                  f" {res['survivors_mean']:>8.1f}±{res['survivors_std']:<4.1f}")

    return results


def run_stats(output_dir):
    """Phase 3: Statistical analysis."""
    print(f"\n{'#' * 60}")
    print(f"  Phase 3: Statistical Analysis")
    print(f"{'#' * 60}\n")

    eval_path = os.path.join(output_dir, 'eval', 'eval_results.json')
    if not os.path.exists(eval_path):
        print("  ERROR: Run eval phase first.")
        return

    with open(eval_path) as f:
        eval_results = json.load(f)

    stats_results = {}

    # Key comparisons
    comparisons = [
        # Static scenario comparisons
        ('static', 'frontier_informed', 'frontier_baseline', 'Frontier-Informed RL vs Frontier Baseline (static)'),
        ('static', 'frontier_informed', 'naive_rl', 'Frontier-Informed RL vs Naive RL (static)'),
        ('static', 'frontier_dynamic', 'frontier_baseline', 'Frontier+Dynamic RL vs Frontier Baseline (static)'),
        # Dynamic scenario comparisons
        ('dynamic', 'frontier_dynamic', 'frontier_baseline', 'Frontier+Dynamic RL vs Frontier Baseline (dynamic)'),
        ('dynamic', 'frontier_dynamic', 'naive_rl', 'Frontier+Dynamic RL vs Naive RL (dynamic)'),
        ('dynamic', 'frontier_informed', 'frontier_baseline', 'Frontier-Informed RL vs Frontier Baseline (dynamic)'),
        # Cross-scenario: frontier baseline degradation
        ('cross', 'frontier_baseline_static', 'frontier_baseline_dynamic', 'Frontier Baseline: static vs dynamic'),
        # Cross-scenario: RL robustness
        ('cross', 'frontier_dynamic_static', 'frontier_dynamic_dynamic', 'Frontier+Dynamic RL: static vs dynamic'),
    ]

    for scenario, agent_a, agent_b, description in comparisons:
        if scenario == 'cross':
            # Cross-scenario comparisons
            parts_a = agent_a.rsplit('_', 1)
            parts_b = agent_b.rsplit('_', 1)
            name_a, scen_a = parts_a[0], parts_a[1]
            name_b, scen_b = parts_b[0], parts_b[1]
            data_a = eval_results.get(scen_a, {}).get(name_a, {})
            data_b = eval_results.get(scen_b, {}).get(name_b, {})
        else:
            data_a = eval_results.get(scenario, {}).get(agent_a, {})
            data_b = eval_results.get(scenario, {}).get(agent_b, {})

        if not data_a or not data_b:
            print(f"  SKIP: {description} (missing data)")
            continue

        key = f"{agent_a}_vs_{agent_b}_{scenario}"
        stats_results[key] = {
            'description': description,
            'metrics': {},
        }

        for metric in ['reward', 'coverage', 'survivors']:
            vals_a = data_a.get(f'{metric}_values', [])
            vals_b = data_b.get(f'{metric}_values', [])
            if not vals_a or not vals_b:
                continue

            label_a = agent_a if scenario != 'cross' else f"{name_a}({scen_a})"
            label_b = agent_b if scenario != 'cross' else f"{name_b}({scen_b})"
            test = compute_statistical_tests(vals_a, vals_b, label_a, label_b, metric)
            stats_results[key]['metrics'][metric] = test

            sig = "***" if test['p_value'] < 0.001 else "**" if test['p_value'] < 0.01 else "*" if test['p_value'] < 0.05 else "ns"
            print(f"  {description}")
            print(f"    {metric}: d={test['cohens_d']:.2f} ({test['effect_size']}), "
                  f"p={test['p_value']:.4f} {sig}, "
                  f"diff={test['difference']:.2f} [{test['ci_95_lower']:.2f}, {test['ci_95_upper']:.2f}]")

    # Save stats
    stats_path = os.path.join(output_dir, 'eval', 'statistical_tests.json')
    with open(stats_path, 'w') as f:
        json.dump(stats_results, f, indent=2)
    print(f"\n  Statistical tests saved to {stats_path}")

    # Print paper-ready summary
    print(f"\n  {'=' * 80}")
    print(f"  PAPER-READY SUMMARY")
    print(f"  {'=' * 80}")

    for key, data in stats_results.items():
        desc = data['description']
        metrics = data.get('metrics', {})
        if 'reward' in metrics:
            m = metrics['reward']
            sig = "***" if m['p_value'] < 0.001 else "**" if m['p_value'] < 0.01 else "*" if m['p_value'] < 0.05 else "ns"
            print(f"\n  {desc}")
            print(f"    Reward: {m['a_mean']:.2f}±{m['a_std']:.1f} vs {m['b_mean']:.2f}±{m['b_std']:.1f} "
                  f"(Δ={m['difference']:+.2f}, {m['improvement_pct']:+.1f}%, d={m['cohens_d']:.2f}, p={m['p_value']:.4f}{sig})")

    return stats_results


def main():
    parser = argparse.ArgumentParser(description='Frontier comparison experiment')
    parser.add_argument('--phase', type=str, default='all',
                        choices=['train', 'eval', 'stats', 'all'])
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--timesteps', type=int, default=500000)
    parser.add_argument('--n-episodes', type=int, default=50)
    parser.add_argument('--output-dir', type=str, default='results/frontier_comparison')
    args = parser.parse_args()

    print(f"\n{'#' * 60}")
    print(f"  Algorithm-Informed RL with Dynamic NFZ")
    print(f"  Frontier Comparison Experiment")
    print(f"  Time: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print(f"  Output: {args.output_dir}")
    print(f"{'#' * 60}\n")

    os.makedirs(args.output_dir, exist_ok=True)

    if args.phase in ('train', 'all'):
        run_train(args.output_dir, args.seed, args.timesteps)

    if args.phase in ('eval', 'all'):
        run_eval(args.output_dir, args.seed, args.n_episodes)

    if args.phase in ('stats', 'all'):
        run_stats(args.output_dir)

    print(f"\n{'#' * 60}")
    print(f"  Experiment complete! Results in {args.output_dir}/")
    print(f"{'#' * 60}\n")


if __name__ == '__main__':
    main()

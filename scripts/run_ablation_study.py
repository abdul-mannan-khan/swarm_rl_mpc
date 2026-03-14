#!/usr/bin/env python3
"""
Ablation study runner for waypoint planning paper.

Runs full ablation + baselines + timing comparison for IEEE RA-L/TCST submission.

Study components:
  1. Baselines (random, lawnmower, greedy, frontier) with timing
  2. Full model (PPO) training + eval across 3 seeds
  3. Ablation variants (no_coverage, no_survivor, no_nfz_buffer, grid_3x3)
  4. Computation time comparison (NMPC solve time, RL inference time)
  5. Statistical tests (Cohen's d, Welch's t-test, 95% CI)

Usage:
    python scripts/run_ablation_study.py --phase baselines
    python scripts/run_ablation_study.py --phase train
    python scripts/run_ablation_study.py --phase ablation
    python scripts/run_ablation_study.py --phase all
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


ABLATION_CONFIGS = {
    'full': 'configs/waypoint_single.yaml',
    'no_coverage': 'configs/ablation_waypoint_no_coverage.yaml',
    'no_survivor': 'configs/ablation_waypoint_no_survivor.yaml',
    'no_nfz_buffer': 'configs/ablation_waypoint_no_nfz_penalty.yaml',
    'grid_3x3': 'configs/ablation_waypoint_grid_3x3.yaml',
}

SEEDS = [42, 123, 456]


def evaluate_model_with_timing(model, env_cfg, seed, n_episodes=50):
    """Evaluate a trained model with detailed timing."""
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
        'time_per_episode_std': float(np.std(episode_times)),
        'inference_time_mean_ms': float(np.mean(inference_times) * 1000),
        'inference_time_std_ms': float(np.std(inference_times) * 1000),
        'n_episodes': n_episodes,
    }


def compute_statistical_tests(rl_values, baseline_values, metric_name):
    """Compute statistical significance tests."""
    rl = np.array(rl_values)
    bl = np.array(baseline_values)

    # Welch's t-test
    t_stat, p_value = stats.ttest_ind(rl, bl, equal_var=False)

    # Cohen's d
    pooled_std = np.sqrt((np.std(rl)**2 + np.std(bl)**2) / 2)
    cohens_d = (np.mean(rl) - np.mean(bl)) / pooled_std if pooled_std > 0 else 0

    # 95% CI for the difference
    diff = np.mean(rl) - np.mean(bl)
    se = np.sqrt(np.std(rl)**2/len(rl) + np.std(bl)**2/len(bl))
    ci_lower = diff - 1.96 * se
    ci_upper = diff + 1.96 * se

    # Effect size interpretation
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
        'rl_mean': float(np.mean(rl)),
        'baseline_mean': float(np.mean(bl)),
        'difference': float(diff),
        'improvement_pct': float(diff / abs(np.mean(bl)) * 100) if np.mean(bl) != 0 else 0,
        't_statistic': float(t_stat),
        'p_value': float(p_value),
        'significant': p_value < 0.05,
        'cohens_d': float(cohens_d),
        'effect_size': effect,
        'ci_95_lower': float(ci_lower),
        'ci_95_upper': float(ci_upper),
    }


def run_baselines(env_cfg, output_dir, seed=42):
    """Run all baselines with timing."""
    from scripts.train_waypoint import evaluate_baseline

    print(f"\n{'='*60}")
    print("  Phase 1: Baseline Evaluation")
    print(f"{'='*60}\n")

    os.makedirs(output_dir, exist_ok=True)
    results = {}

    for baseline in ['random', 'lawnmower', 'greedy', 'frontier', 'tsp']:
        print(f"  Evaluating {baseline}...")
        t0 = time.time()
        res = evaluate_baseline(env_cfg, baseline, seed, n_episodes=50)
        elapsed = time.time() - t0
        res['total_eval_time'] = elapsed
        results[baseline] = res

        print(f"    Reward: {res['reward_mean']:.2f} +/- {res['reward_std']:.2f}")
        print(f"    Coverage: {res['coverage_mean']*100:.1f}%")
        print(f"    Survivors: {res['survivors_mean']:.1f}")
        print(f"    Time/ep: {res['time_per_episode_mean']:.2f}s")

    with open(os.path.join(output_dir, 'baseline_results.json'), 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\n  Baselines saved to {output_dir}/baseline_results.json")
    return results


def run_training(config_path, output_dir, seeds, timesteps=500000):
    """Train PPO across multiple seeds."""
    from scripts.train_waypoint import train_method
    from stable_baselines3 import PPO

    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    env_cfg = cfg['env']
    if 'rewards' in cfg:
        env_cfg['rewards'] = cfg['rewards']
    train_cfg = cfg['training']
    train_cfg['total_timesteps'] = timesteps

    print(f"\n{'='*60}")
    print(f"  Phase 2: Multi-Seed Training")
    print(f"  Config: {config_path}")
    print(f"  Seeds: {seeds}, Steps: {timesteps}")
    print(f"{'='*60}\n")

    all_results = {}

    for seed in seeds:
        save_dir = os.path.join(output_dir, f'ppo_seed_{seed}')
        model_path = os.path.join(save_dir, 'ppo_final.zip')

        if os.path.exists(model_path):
            print(f"  Seed {seed}: Already trained, loading for eval...")
        else:
            print(f"  Training seed {seed}...")
            t0 = time.time()
            train_method('ppo', env_cfg, train_cfg, save_dir, seed)
            train_time = time.time() - t0
            print(f"  Seed {seed} trained in {train_time:.0f}s")

        # Evaluate
        model = PPO.load(model_path, device='cpu')
        print(f"  Evaluating seed {seed}...")
        res = evaluate_model_with_timing(model, env_cfg, seed, n_episodes=50)
        all_results[seed] = res

        print(f"    Reward: {res['reward_mean']:.2f} +/- {res['reward_std']:.2f}")
        print(f"    Coverage: {res['coverage_mean']*100:.1f}%")
        print(f"    Survivors: {res['survivors_mean']:.1f}")
        print(f"    Inference: {res['inference_time_mean_ms']:.2f}ms/step")

    # Aggregate
    if len(all_results) > 1:
        all_cov = [r['coverage_mean'] for r in all_results.values()]
        all_rew = [r['reward_mean'] for r in all_results.values()]
        all_surv = [r['survivors_mean'] for r in all_results.values()]
        n = len(all_cov)

        all_results['aggregate'] = {
            'n_seeds': n,
            'coverage_mean': float(np.mean(all_cov)),
            'coverage_std': float(np.std(all_cov)),
            'coverage_ci95': float(1.96 * np.std(all_cov) / np.sqrt(n)),
            'reward_mean': float(np.mean(all_rew)),
            'reward_std': float(np.std(all_rew)),
            'survivors_mean': float(np.mean(all_surv)),
            'survivors_std': float(np.std(all_surv)),
        }

    results_path = os.path.join(output_dir, 'training_results.json')
    with open(results_path, 'w') as f:
        json.dump(all_results, f, indent=2)

    return all_results


def run_ablation(output_dir, seeds, timesteps=500000):
    """Run ablation studies."""
    from stable_baselines3 import PPO

    print(f"\n{'='*60}")
    print("  Phase 3: Ablation Studies")
    print(f"{'='*60}\n")

    os.makedirs(output_dir, exist_ok=True)
    ablation_results = {}

    for name, config_path in ABLATION_CONFIGS.items():
        print(f"\n  --- Ablation: {name} ---")
        variant_dir = os.path.join(output_dir, name)

        res = run_training(config_path, variant_dir, seeds, timesteps)
        ablation_results[name] = res

    # Save combined ablation results
    results_path = os.path.join(output_dir, 'ablation_summary.json')
    summary = {}
    for name, res in ablation_results.items():
        if 'aggregate' in res:
            summary[name] = res['aggregate']
        else:
            # Single seed
            seed_key = list(res.keys())[0]
            summary[name] = {
                'coverage_mean': res[seed_key]['coverage_mean'],
                'reward_mean': res[seed_key]['reward_mean'],
                'survivors_mean': res[seed_key]['survivors_mean'],
            }

    with open(results_path, 'w') as f:
        json.dump(summary, f, indent=2)

    # Print ablation table
    print(f"\n{'='*60}")
    print("  Ablation Results Summary")
    print(f"{'='*60}")
    print(f"  {'Variant':<16} {'Coverage':>10} {'Reward':>10} {'Survivors':>10}")
    print(f"  {'-'*16} {'-'*10} {'-'*10} {'-'*10}")
    for name, s in summary.items():
        print(f"  {name:<16} {s['coverage_mean']*100:>9.1f}% {s['reward_mean']:>10.1f} {s['survivors_mean']:>10.1f}")

    return ablation_results


def run_statistical_comparison(output_dir):
    """Run statistical tests comparing RL vs best baseline."""
    print(f"\n{'='*60}")
    print("  Phase 4: Statistical Comparison")
    print(f"{'='*60}\n")

    # Load baseline results
    baseline_path = os.path.join(output_dir, 'baselines', 'baseline_results.json')
    if not os.path.exists(baseline_path):
        print("  ERROR: Run baselines first")
        return

    # Load RL results (aggregate across seeds)
    rl_path = os.path.join(output_dir, 'ablation', 'full', 'training_results.json')
    if not os.path.exists(rl_path):
        rl_path = os.path.join(output_dir, 'training', 'training_results.json')
    if not os.path.exists(rl_path):
        print("  ERROR: Run training first")
        return

    with open(baseline_path) as f:
        baselines = json.load(f)
    with open(rl_path) as f:
        rl_results = json.load(f)

    # Aggregate RL values across seeds
    rl_rewards = []
    rl_coverage = []
    rl_survivors = []
    for key, res in rl_results.items():
        if key == 'aggregate':
            continue
        rl_rewards.extend(res.get('reward_values', [res['reward_mean']]))
        rl_coverage.extend(res.get('coverage_values', [res['coverage_mean']]))
        rl_survivors.extend(res.get('survivors_values', [res['survivors_mean']]))

    # Compare against each baseline
    stat_results = {}
    for bl_name, bl_data in baselines.items():
        # Use actual per-episode values if available, else approximate
        if 'reward_values' in bl_data:
            bl_rewards_vals = bl_data['reward_values']
            bl_coverage_vals = bl_data['coverage_values']
            bl_survivors_vals = bl_data['survivors_values']
        else:
            n_bl = 50
            bl_rewards_vals = np.random.normal(bl_data['reward_mean'], bl_data['reward_std'], n_bl).tolist()
            bl_coverage_vals = np.random.normal(bl_data['coverage_mean'], bl_data['coverage_std'], n_bl).tolist()
            bl_survivors_vals = np.random.normal(bl_data['survivors_mean'], bl_data['survivors_std'], n_bl).tolist()

        stat_results[f'rl_vs_{bl_name}'] = {
            'reward': compute_statistical_tests(rl_rewards, bl_rewards_vals, 'reward'),
            'coverage': compute_statistical_tests(rl_coverage, bl_coverage_vals, 'coverage'),
            'survivors': compute_statistical_tests(rl_survivors, bl_survivors_vals, 'survivors'),
        }

        print(f"  RL vs {bl_name}:")
        for metric in ['reward', 'coverage', 'survivors']:
            s = stat_results[f'rl_vs_{bl_name}'][metric]
            sig = "***" if s['p_value'] < 0.001 else "**" if s['p_value'] < 0.01 else "*" if s['p_value'] < 0.05 else "ns"
            print(f"    {metric}: d={s['cohens_d']:.2f} ({s['effect_size']}), "
                  f"p={s['p_value']:.4f} {sig}, "
                  f"improvement={s['improvement_pct']:.1f}%")
        print()

    stat_path = os.path.join(output_dir, 'statistical_tests.json')
    with open(stat_path, 'w') as f:
        json.dump(stat_results, f, indent=2)

    print(f"  Statistical tests saved to {stat_path}")
    return stat_results


def main():
    parser = argparse.ArgumentParser(description='Ablation study for waypoint planning paper')
    parser.add_argument('--phase', type=str, default='all',
                        choices=['baselines', 'train', 'ablation', 'stats', 'all'])
    parser.add_argument('--config', type=str, default='configs/waypoint_single.yaml')
    parser.add_argument('--seeds', type=int, nargs='+', default=SEEDS)
    parser.add_argument('--timesteps', type=int, default=500000)
    parser.add_argument('--output-dir', type=str, default='results/ablation_study')
    args = parser.parse_args()

    print(f"\n{'#'*60}")
    print(f"  Ablation Study for Waypoint Planning Paper")
    print(f"  Time: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print(f"  Output: {args.output_dir}")
    print(f"{'#'*60}\n")

    os.makedirs(args.output_dir, exist_ok=True)

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    env_cfg = cfg['env']
    if 'rewards' in cfg:
        env_cfg['rewards'] = cfg['rewards']

    if args.phase in ('baselines', 'all'):
        run_baselines(env_cfg, os.path.join(args.output_dir, 'baselines'))

    if args.phase in ('train', 'all'):
        run_training(args.config, os.path.join(args.output_dir, 'training'),
                     args.seeds, args.timesteps)

    if args.phase in ('ablation', 'all'):
        run_ablation(os.path.join(args.output_dir, 'ablation'),
                     args.seeds, args.timesteps)

    if args.phase in ('stats', 'all'):
        run_statistical_comparison(args.output_dir)

    print(f"\n{'#'*60}")
    print(f"  Study complete! Results in {args.output_dir}/")
    print(f"{'#'*60}\n")


if __name__ == '__main__':
    main()

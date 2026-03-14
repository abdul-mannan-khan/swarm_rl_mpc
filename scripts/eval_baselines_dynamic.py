#!/usr/bin/env python3
"""Evaluate baselines under BOTH static and dynamic NFZ scenarios.
Critical for paper: shows frontier breaks under dynamic NFZ."""

import sys, os, json, yaml, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from scripts.train_waypoint import evaluate_baseline

# Load both configs
with open('configs/waypoint_frontier_informed.yaml') as f:
    static_cfg = yaml.safe_load(f)
static_env = static_cfg['env']
if 'rewards' in static_cfg:
    static_env['rewards'] = static_cfg['rewards']

with open('configs/waypoint_frontier_dynamic.yaml') as f:
    dynamic_cfg = yaml.safe_load(f)
dynamic_env = dynamic_cfg['env']
if 'rewards' in dynamic_cfg:
    dynamic_env['rewards'] = dynamic_cfg['rewards']

baselines = ['frontier', 'random', 'greedy', 'lawnmower']
scenarios = [('static', static_env), ('dynamic', dynamic_env)]
results = {}

for scenario_name, env_cfg in scenarios:
    results[scenario_name] = {}
    for bl in baselines:
        print(f"\n{'='*60}")
        print(f"  Evaluating: {bl} | Scenario: {scenario_name}")
        print(f"{'='*60}")
        t0 = time.time()
        res = evaluate_baseline(env_cfg, bl, seed=42, n_episodes=50)
        elapsed = time.time() - t0
        results[scenario_name][bl] = res
        print(f"  Reward:    {res['reward_mean']:.1f} +/- {res['reward_std']:.1f}")
        print(f"  Coverage:  {res['coverage_mean']*100:.1f}%")
        print(f"  Survivors: {res['survivors_mean']:.1f}")
        print(f"  Time:      {elapsed:.0f}s")

# Save results
os.makedirs('results/baseline_dynamic_comparison', exist_ok=True)
with open('results/baseline_dynamic_comparison/results.json', 'w') as f:
    json.dump(results, f, indent=2)

# Print comparison table
print(f"\n{'='*70}")
print(f"  BASELINE COMPARISON: Static vs Dynamic NFZ")
print(f"{'='*70}")
print(f"  {'Baseline':<12} | {'Static Reward':>14} | {'Dynamic Reward':>14} | {'Drop':>8}")
print(f"  {'-'*12}-+-{'-'*14}-+-{'-'*14}-+-{'-'*8}")
for bl in baselines:
    s = results['static'][bl]
    d = results['dynamic'][bl]
    drop = (s['reward_mean'] - d['reward_mean']) / max(abs(s['reward_mean']), 1) * 100
    print(f"  {bl:<12} | {s['reward_mean']:>10.1f}±{s['reward_std']:<4.0f} | {d['reward_mean']:>10.1f}±{d['reward_std']:<4.0f} | {drop:>+6.1f}%")

print(f"\n  {'Baseline':<12} | {'Static Cov':>10} | {'Dynamic Cov':>11} | {'Static Surv':>11} | {'Dynamic Surv':>12}")
print(f"  {'-'*12}-+-{'-'*10}-+-{'-'*11}-+-{'-'*11}-+-{'-'*12}")
for bl in baselines:
    s = results['static'][bl]
    d = results['dynamic'][bl]
    print(f"  {bl:<12} | {s['coverage_mean']*100:>8.1f}%  | {d['coverage_mean']*100:>9.1f}%  | {s['survivors_mean']:>9.1f}   | {d['survivors_mean']:>10.1f}")

print(f"\nResults saved to results/baseline_dynamic_comparison/results.json")

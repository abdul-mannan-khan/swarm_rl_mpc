#!/usr/bin/env python3
"""
Generate publication-ready LaTeX tables for IEEE Access paper.

Reads results JSON files and outputs LaTeX table code for:
  1. Baseline comparison table (all methods)
  2. Ablation study table
  3. Scalability table (1, 2, 4, 8 drones)
  4. Computation time table
  5. Statistical significance table

Usage:
    python scripts/generate_latex_tables.py --results-dir results/ablation_study
"""

import sys
import os
import json
import argparse
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))


def load_json(path):
    """Load JSON file, return empty dict if missing."""
    if not os.path.exists(path):
        print(f"  Warning: {path} not found")
        return {}
    with open(path) as f:
        return json.load(f)


def format_pm(mean, std, precision=1):
    """Format as mean ± std."""
    return f"{mean:.{precision}f} $\\pm$ {std:.{precision}f}"


def format_pct(val, precision=1):
    """Format as percentage."""
    return f"{val*100:.{precision}f}\\%"


def format_pct_pm(mean, std, precision=1):
    """Format percentage with std."""
    return f"{mean*100:.{precision}f} $\\pm$ {std*100:.{precision}f}\\%"


def significance_stars(p_value):
    """Return significance stars."""
    if p_value < 0.001:
        return "$^{***}$"
    elif p_value < 0.01:
        return "$^{**}$"
    elif p_value < 0.05:
        return "$^{*}$"
    return ""


def generate_comparison_table(baseline_results, rl_results=None):
    """Table 1: Method comparison (baselines + RL)."""
    print("\n% ===== Table: Method Comparison =====")
    print("\\begin{table}[ht]")
    print("\\centering")
    print("\\caption{Performance comparison of coverage planning methods. "
          "Results averaged over 50 evaluation episodes.}")
    print("\\label{tab:comparison}")
    print("\\begin{tabular}{lccc}")
    print("\\toprule")
    print("Method & Coverage (\\%) & Survivors & Reward \\\\")
    print("\\midrule")

    # Order: random, lawnmower, greedy, frontier, tsp, then RL
    method_labels = {
        'random': 'Random',
        'lawnmower': 'Lawnmower',
        'greedy': 'Greedy Nearest',
        'frontier': 'Frontier~\\cite{yamauchi1997frontier}',
        'tsp': 'TSP-NN',
    }

    best_cov = 0
    best_surv = 0
    best_rew = -float('inf')

    # Collect all values to find best
    all_methods = {}
    for name in ['random', 'lawnmower', 'greedy', 'frontier', 'tsp']:
        if name in baseline_results:
            r = baseline_results[name]
            all_methods[name] = r
            best_cov = max(best_cov, r['coverage_mean'])
            best_surv = max(best_surv, r['survivors_mean'])
            best_rew = max(best_rew, r['reward_mean'])

    if rl_results and 'aggregate' in rl_results:
        agg = rl_results['aggregate']
        best_cov = max(best_cov, agg['coverage_mean'])
        best_surv = max(best_surv, agg['survivors_mean'])
        best_rew = max(best_rew, agg['reward_mean'])

    # Print baseline rows
    for name in ['random', 'lawnmower', 'greedy', 'frontier', 'tsp']:
        if name not in baseline_results:
            continue
        r = baseline_results[name]
        label = method_labels.get(name, name)

        cov_str = format_pct_pm(r['coverage_mean'], r['coverage_std'])
        surv_str = format_pm(r['survivors_mean'], r['survivors_std'])
        rew_str = format_pm(r['reward_mean'], r['reward_std'], 0)

        # Bold best
        if abs(r['coverage_mean'] - best_cov) < 1e-6:
            cov_str = "\\textbf{" + cov_str + "}"
        if abs(r['survivors_mean'] - best_surv) < 1e-6:
            surv_str = "\\textbf{" + surv_str + "}"
        if abs(r['reward_mean'] - best_rew) < 1e-6:
            rew_str = "\\textbf{" + rew_str + "}"

        print(f"{label} & {cov_str} & {surv_str} & {rew_str} \\\\")

    # RL row
    if rl_results and 'aggregate' in rl_results:
        print("\\midrule")
        agg = rl_results['aggregate']
        cov_str = format_pct_pm(agg['coverage_mean'], agg.get('coverage_std', 0))
        surv_str = format_pm(agg['survivors_mean'], agg.get('survivors_std', 0))
        rew_str = format_pm(agg['reward_mean'], agg.get('reward_std', 0), 0)

        if abs(agg['coverage_mean'] - best_cov) < 1e-6:
            cov_str = "\\textbf{" + cov_str + "}"
        if abs(agg['survivors_mean'] - best_surv) < 1e-6:
            surv_str = "\\textbf{" + surv_str + "}"
        if abs(agg['reward_mean'] - best_rew) < 1e-6:
            rew_str = "\\textbf{" + rew_str + "}"

        n_seeds = agg.get('n_seeds', 3)
        print(f"\\textbf{{PPO (ours)}} & {cov_str} & {surv_str} & {rew_str} \\\\")

    print("\\bottomrule")
    print("\\end{tabular}")
    print("\\end{table}")


def generate_ablation_table(ablation_results):
    """Table 2: Ablation study."""
    print("\n% ===== Table: Ablation Study =====")
    print("\\begin{table}[ht]")
    print("\\centering")
    print("\\caption{Ablation study. Each row removes one component from the full model. "
          "$\\Delta$ shows change relative to full model.}")
    print("\\label{tab:ablation}")
    print("\\begin{tabular}{lcccc}")
    print("\\toprule")
    print("Variant & Coverage (\\%) & Survivors & Reward & $\\Delta$ Reward \\\\")
    print("\\midrule")

    variant_labels = {
        'full': 'Full model',
        'no_coverage': 'w/o coverage reward',
        'no_survivor': 'w/o survivor reward',
        'no_nfz_buffer': 'w/o NFZ buffer penalty',
        'grid_3x3': '3$\\times$3 grid (9 actions)',
    }

    full_reward = ablation_results.get('full', {}).get('reward_mean', 0)

    for name in ['full', 'no_coverage', 'no_survivor', 'no_nfz_buffer', 'grid_3x3']:
        if name not in ablation_results:
            continue
        r = ablation_results[name]
        label = variant_labels.get(name, name)

        cov_str = format_pct(r['coverage_mean'])
        surv_str = f"{r['survivors_mean']:.1f}"
        rew_str = f"{r['reward_mean']:.0f}"

        delta = r['reward_mean'] - full_reward
        if name == 'full':
            delta_str = "---"
        else:
            sign = "+" if delta >= 0 else ""
            delta_str = f"{sign}{delta:.0f}"
            if delta < 0:
                delta_str = "\\textcolor{red}{" + delta_str + "}"

        if name == 'full':
            print(f"\\textbf{{{label}}} & {cov_str} & {surv_str} & \\textbf{{{rew_str}}} & {delta_str} \\\\")
            print("\\midrule")
        else:
            print(f"{label} & {cov_str} & {surv_str} & {rew_str} & {delta_str} \\\\")

    print("\\bottomrule")
    print("\\end{tabular}")
    print("\\end{table}")


def generate_timing_table(baseline_results, rl_results=None):
    """Table 3: Computation time comparison."""
    print("\n% ===== Table: Computation Time =====")
    print("\\begin{table}[ht]")
    print("\\centering")
    print("\\caption{Computation time per decision step. All methods use the same "
          "NMPC backend for trajectory execution.}")
    print("\\label{tab:timing}")
    print("\\begin{tabular}{lcc}")
    print("\\toprule")
    print("Method & Time/Episode (s) & Time/Step (ms) \\\\")
    print("\\midrule")

    method_labels = {
        'random': 'Random',
        'lawnmower': 'Lawnmower',
        'greedy': 'Greedy Nearest',
        'frontier': 'Frontier',
        'tsp': 'TSP-NN',
    }

    for name in ['random', 'lawnmower', 'greedy', 'frontier', 'tsp']:
        if name not in baseline_results:
            continue
        r = baseline_results[name]
        label = method_labels.get(name, name)
        ep_time = r.get('time_per_episode_mean', 0)
        step_time = r.get('time_per_step_mean', 0) * 1000  # to ms

        print(f"{label} & {ep_time:.2f} & {step_time:.1f} \\\\")

    if rl_results:
        print("\\midrule")
        # Get timing from any seed
        for key, res in rl_results.items():
            if key == 'aggregate':
                continue
            ep_time = res.get('time_per_episode_mean', 0)
            inf_time = res.get('inference_time_mean_ms', 0)
            print(f"\\textbf{{PPO (ours)}} & {ep_time:.2f} & {inf_time:.1f} (inference) \\\\")
            break

    print("\\bottomrule")
    print("\\end{tabular}")
    print("\\end{table}")


def generate_statistical_table(stat_results):
    """Table 4: Statistical significance tests."""
    print("\n% ===== Table: Statistical Tests =====")
    print("\\begin{table}[ht]")
    print("\\centering")
    print("\\caption{Statistical comparison of PPO vs. baselines. "
          "Cohen's $d$ effect size and Welch's $t$-test $p$-value. "
          "$^{*}p<0.05$, $^{**}p<0.01$, $^{***}p<0.001$.}")
    print("\\label{tab:stats}")
    print("\\begin{tabular}{llcccc}")
    print("\\toprule")
    print("Comparison & Metric & Improvement & Cohen's $d$ & $p$-value \\\\")
    print("\\midrule")

    comparison_labels = {
        'rl_vs_random': 'vs. Random',
        'rl_vs_lawnmower': 'vs. Lawnmower',
        'rl_vs_greedy': 'vs. Greedy',
        'rl_vs_frontier': 'vs. Frontier',
        'rl_vs_tsp': 'vs. TSP-NN',
    }

    for comp_name in ['rl_vs_random', 'rl_vs_lawnmower', 'rl_vs_greedy', 'rl_vs_frontier', 'rl_vs_tsp']:
        if comp_name not in stat_results:
            continue
        comp = stat_results[comp_name]
        label = comparison_labels.get(comp_name, comp_name)

        first = True
        for metric in ['coverage', 'survivors', 'reward']:
            if metric not in comp:
                continue
            s = comp[metric]
            stars = significance_stars(s['p_value'])

            metric_label = metric.capitalize()
            imp_str = f"{s['improvement_pct']:+.1f}\\%"
            d_str = f"{s['cohens_d']:.2f} ({s['effect_size']})"
            p_str = f"{s['p_value']:.4f}{stars}"

            if first:
                print(f"{label} & {metric_label} & {imp_str} & {d_str} & {p_str} \\\\")
                first = False
            else:
                print(f" & {metric_label} & {imp_str} & {d_str} & {p_str} \\\\")
        print("\\midrule")

    # Remove last midrule, replace with bottomrule
    print("\\bottomrule")
    print("\\end{tabular}")
    print("\\end{table}")


def generate_scalability_table(scalability_results):
    """Table 5: Scalability with number of drones."""
    print("\n% ===== Table: Scalability =====")
    print("\\begin{table}[ht]")
    print("\\centering")
    print("\\caption{Scalability analysis with increasing swarm size. "
          "All use shared PPO policy with parameter sharing.}")
    print("\\label{tab:scalability}")
    print("\\begin{tabular}{ccccc}")
    print("\\toprule")
    print("Drones & Coverage (\\%) & Survivors & Time (s) & Speedup \\\\")
    print("\\midrule")

    base_time = None
    for n_drones, r in sorted(scalability_results.items(), key=lambda x: int(x[0])):
        cov_str = format_pct(r['coverage_mean'])
        surv_str = f"{r['survivors_mean']:.1f}"
        time_str = f"{r.get('mission_time_mean', 0):.0f}"

        if base_time is None:
            base_time = r.get('mission_time_mean', 1)
            speedup_str = "1.0$\\times$"
        else:
            speedup = base_time / max(r.get('mission_time_mean', 1), 1e-6)
            speedup_str = f"{speedup:.1f}$\\times$"

        print(f"{n_drones} & {cov_str} & {surv_str} & {time_str} & {speedup_str} \\\\")

    print("\\bottomrule")
    print("\\end{tabular}")
    print("\\end{table}")


def generate_v2_results_table(v2_results):
    """Table: V2 NMPC weight tuning results."""
    print("\n% ===== Table: V2 NMPC Weight Tuning =====")
    print("\\begin{table}[ht]")
    print("\\centering")
    print("\\caption{Architecture 2: RL-tuned NMPC weight results across seeds. "
          "Baseline uses fixed nominal NMPC weights.}")
    print("\\label{tab:v2_results}")
    print("\\begin{tabular}{lccc}")
    print("\\toprule")
    print("Configuration & Reward & Survivors & NFZ Violations \\\\")
    print("\\midrule")

    if 'baseline' in v2_results:
        bl = v2_results['baseline']
        print(f"Fixed NMPC (baseline) & {format_pm(bl['reward_mean'], bl['reward_std'], 1)} "
              f"& {format_pm(bl['survivors_mean'], bl['survivors_std'])} "
              f"& {bl.get('nfz_violations', 0)} \\\\")
        print("\\midrule")

    for key in sorted(v2_results.keys()):
        if key in ('baseline', 'aggregate'):
            continue
        try:
            seed = int(key)
        except (ValueError, TypeError):
            continue
        r = v2_results[key]
        print(f"PPO seed {seed} & {format_pm(r['reward_mean'], r['reward_std'], 1)} "
              f"& {format_pm(r['survivors_mean'], r['survivors_std'])} "
              f"& {r.get('nfz_violations', 0)} \\\\")

    if 'aggregate' in v2_results:
        print("\\midrule")
        agg = v2_results['aggregate']
        print(f"\\textbf{{PPO (mean)}} & \\textbf{{{format_pm(agg['reward_mean'], agg['reward_std'], 1)}}} "
              f"& \\textbf{{{format_pm(agg['survivors_mean'], agg['survivors_std'])}}} "
              f"& --- \\\\")

    print("\\bottomrule")
    print("\\end{tabular}")
    print("\\end{table}")


def main():
    parser = argparse.ArgumentParser(description='Generate LaTeX tables for paper')
    parser.add_argument('--results-dir', type=str, default='results/ablation_study',
                        help='Directory containing result JSON files')
    parser.add_argument('--v2-results', type=str, default='models/swarm_v2_multiseed/multiseed_results.json',
                        help='V2 NMPC tuning results')
    parser.add_argument('--output', type=str, default=None,
                        help='Output file (default: stdout)')
    parser.add_argument('--table', type=str, default='all',
                        choices=['all', 'comparison', 'ablation', 'timing', 'stats', 'scalability', 'v2'])
    args = parser.parse_args()

    if args.output:
        sys.stdout = open(args.output, 'w')

    results_dir = args.results_dir

    # Load all available results
    baseline_results = load_json(os.path.join(results_dir, 'baselines', 'baseline_results.json'))
    training_results = load_json(os.path.join(results_dir, 'training', 'training_results.json'))
    ablation_results = load_json(os.path.join(results_dir, 'ablation', 'ablation_summary.json'))
    stat_results = load_json(os.path.join(results_dir, 'statistical_tests.json'))
    scalability_results = load_json(os.path.join(results_dir, 'scalability_results.json'))
    v2_results = load_json(args.v2_results)

    print("% Auto-generated LaTeX tables for IEEE Access paper")
    print("% Generated by scripts/generate_latex_tables.py")
    print()

    if args.table in ('all', 'comparison') and baseline_results:
        generate_comparison_table(baseline_results, training_results)

    if args.table in ('all', 'ablation') and ablation_results:
        generate_ablation_table(ablation_results)

    if args.table in ('all', 'timing') and baseline_results:
        generate_timing_table(baseline_results, training_results)

    if args.table in ('all', 'stats') and stat_results:
        generate_statistical_table(stat_results)

    if args.table in ('all', 'scalability') and scalability_results:
        generate_scalability_table(scalability_results)

    if args.table in ('all', 'v2') and v2_results:
        generate_v2_results_table(v2_results)

    if args.output:
        sys.stdout.close()
        print(f"Tables written to {args.output}", file=sys.stderr)


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""
Train RL agents for waypoint-based coverage planning.

NEW ARCHITECTURE: RL selects target grid cells, NMPC executes with fixed weights.

Methods: PPO (primary for discrete actions), DQN (alternative)
Baselines: Random, Lawnmower, Greedy nearest

Features:
  - Periodic checkpointing
  - Resume from checkpoint after interruption
  - Graceful shutdown on SIGTERM/SIGINT
  - Comparison against baselines
"""

import sys
import os
import signal
import argparse
import time
import json
import yaml
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import gymnasium as gym
from gymnasium.envs.registration import register
from stable_baselines3 import PPO, DQN
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize
from stable_baselines3.common.callbacks import EvalCallback, BaseCallback
from stable_baselines3.common.monitor import Monitor

from src.env.waypoint_planner_env import WaypointPlannerEnv
from src.env.coverage_grid import CoverageGrid, GridConfig


# Register environment
register(
    id='WaypointPlanner-v0',
    entry_point='src.env.waypoint_planner_env:WaypointPlannerEnv',
)


# Global reference for signal handler
_shutdown_state = {
    'model': None, 'vec_env': None, 'save_dir': None,
    'method': None, 'shutting_down': False
}


class WaypointMetricsCallback(BaseCallback):
    """Log waypoint planning specific metrics."""

    def __init__(self, verbose=0):
        super().__init__(verbose)
        self._episode_rewards = []
        self._episode_coverage = []
        self._episode_survivors = []
        self._episode_steps = []

    def _on_step(self) -> bool:
        for info in self.locals.get('infos', []):
            if 'episode' in info:
                self._episode_rewards.append(info['episode']['r'])
            if 'coverage_ratio' in info:
                self._episode_coverage.append(info['coverage_ratio'])
            if 'survivors_found' in info:
                self._episode_survivors.append(info['survivors_found'])
            if 'n_steps' in info:
                self._episode_steps.append(info['n_steps'])

        if self.num_timesteps % 5000 == 0 and len(self._episode_rewards) > 0:
            recent_r = self._episode_rewards[-10:]
            recent_c = self._episode_coverage[-10:]
            recent_s = self._episode_survivors[-10:]
            print(f"  Step {self.num_timesteps:8d} | "
                  f"Reward: {np.mean(recent_r):7.2f} | "
                  f"Coverage: {np.mean(recent_c)*100:.1f}% | "
                  f"Survivors: {np.mean(recent_s):.1f}")
        return True


class PeriodicCheckpoint(BaseCallback):
    """Save model + vecnorm + replay buffer at regular intervals."""

    def __init__(self, save_dir: str, method: str, save_freq: int = 20000, verbose=0):
        super().__init__(verbose)
        self.save_dir = save_dir
        self.method = method
        self.save_freq = save_freq

    def _on_step(self) -> bool:
        if self.num_timesteps % self.save_freq == 0:
            self._save_checkpoint()
        return True

    def _save_checkpoint(self):
        ckpt_dir = os.path.join(self.save_dir, 'checkpoint')
        os.makedirs(ckpt_dir, exist_ok=True)

        ckpt_path = os.path.join(ckpt_dir, f'{self.method}_checkpoint')
        self.model.save(ckpt_path)

        env = self.model.get_env()
        if isinstance(env, VecNormalize):
            env.save(os.path.join(ckpt_dir, f'{self.method}_vecnorm.pkl'))

        # Save replay buffer for DQN
        if self.method == 'dqn' and hasattr(self.model, 'replay_buffer'):
            buf_path = os.path.join(ckpt_dir, f'{self.method}_replay_buffer')
            self.model.save_replay_buffer(buf_path)

        print(f"  [Checkpoint] Saved at step {self.num_timesteps} → {ckpt_dir}")


def _shutdown_handler(signum, frame):
    """Gracefully save on SIGTERM/SIGINT."""
    s = _shutdown_state
    if s['shutting_down'] or s['model'] is None:
        sys.exit(1)
    s['shutting_down'] = True

    sig_name = signal.Signals(signum).name
    print(f"\n  [{sig_name}] Saving checkpoint before exit...")

    ckpt_dir = os.path.join(s['save_dir'], 'checkpoint')
    os.makedirs(ckpt_dir, exist_ok=True)

    s['model'].save(os.path.join(ckpt_dir, f"{s['method']}_checkpoint"))

    env = s['model'].get_env()
    if isinstance(env, VecNormalize):
        env.save(os.path.join(ckpt_dir, f"{s['method']}_vecnorm.pkl"))

    if s['method'] == 'dqn' and hasattr(s['model'], 'replay_buffer'):
        s['model'].save_replay_buffer(
            os.path.join(ckpt_dir, f"{s['method']}_replay_buffer"))

    print(f"  Checkpoint saved to {ckpt_dir}. Resume with --resume.")
    sys.exit(0)


signal.signal(signal.SIGTERM, _shutdown_handler)
signal.signal(signal.SIGINT, _shutdown_handler)


def _find_checkpoint(save_dir: str, method: str):
    """Check if a resumable checkpoint exists."""
    ckpt_dir = os.path.join(save_dir, 'checkpoint')
    ckpt_path = os.path.join(ckpt_dir, f'{method}_checkpoint.zip')
    vecnorm_path = os.path.join(ckpt_dir, f'{method}_vecnorm.pkl')
    if os.path.exists(ckpt_path) and os.path.exists(vecnorm_path):
        return ckpt_dir
    return None


def make_env(config: dict, seed: int, rank: int):
    """Create a monitored environment."""
    def _init():
        env = WaypointPlannerEnv(config)
        env = Monitor(env)
        env.reset(seed=seed + rank)
        return env
    return _init


def train_method(method: str, config: dict, train_cfg: dict,
                 save_dir: str, seed: int, resume: bool = False):
    """Train a single RL method with checkpoint/resume support."""
    n_envs = train_cfg.get('n_envs', 8)
    total_timesteps = train_cfg.get('total_timesteps', 500000)
    checkpoint_freq = train_cfg.get('checkpoint_freq', 20000)

    ckpt_dir = _find_checkpoint(save_dir, method)
    resuming = resume and ckpt_dir is not None

    print(f"\n{'='*60}")
    if resuming:
        print(f"  RESUMING {method.upper()} | seed={seed} | from {ckpt_dir}")
    else:
        print(f"  Training {method.upper()} | seed={seed}")
    print(f"{'='*60}\n")

    # Create vectorized environments (SubprocVecEnv for parallel NMPC solves)
    env_fns = [make_env(config, seed, i) for i in range(n_envs)]
    if n_envs > 1:
        vec_env = SubprocVecEnv(env_fns, start_method='fork')
    else:
        vec_env = DummyVecEnv(env_fns)

    if resuming:
        vecnorm_path = os.path.join(ckpt_dir, f'{method}_vecnorm.pkl')
        vec_env = VecNormalize.load(vecnorm_path, vec_env)
        vec_env.training = True
        vec_env.norm_reward = True
    else:
        vec_env = VecNormalize(vec_env, norm_obs=True, norm_reward=True,
                               clip_obs=10.0, clip_reward=10.0)

    # Eval environment
    eval_env_fns = [make_env(config, seed + 100, 0)]
    eval_env = DummyVecEnv(eval_env_fns)
    eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False,
                            clip_obs=10.0, training=False)

    os.makedirs(save_dir, exist_ok=True)

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=os.path.join(save_dir, 'best'),
        log_path=os.path.join(save_dir, 'logs'),
        eval_freq=train_cfg.get('eval_freq', 10000),
        n_eval_episodes=train_cfg.get('eval_episodes', 20),
        deterministic=True,
    )
    metrics_callback = WaypointMetricsCallback()
    checkpoint_callback = PeriodicCheckpoint(
        save_dir=save_dir, method=method, save_freq=checkpoint_freq)

    if resuming:
        ckpt_path = os.path.join(ckpt_dir, f'{method}_checkpoint.zip')
        ModelClass = {'ppo': PPO, 'dqn': DQN}[method]
        model = ModelClass.load(ckpt_path, env=vec_env, device='cpu')

        if method == 'dqn':
            buf_path = os.path.join(ckpt_dir, f'{method}_replay_buffer.pkl')
            if os.path.exists(buf_path):
                model.load_replay_buffer(buf_path)
                print(f"  Replay buffer loaded ({model.replay_buffer.size()} transitions)")

        resumed_steps = model.num_timesteps
        print(f"  Resuming from step {resumed_steps}/{total_timesteps}")
    else:
        method_cfg = train_cfg.get(method, {})
        if method == 'ppo':
            model = PPO(
                'MlpPolicy', vec_env, seed=seed, verbose=0, device='cpu',
                learning_rate=method_cfg.get('learning_rate', 3e-4),
                n_steps=method_cfg.get('n_steps', 2048),
                batch_size=method_cfg.get('batch_size', 256),
                n_epochs=method_cfg.get('n_epochs', 10),
                gamma=method_cfg.get('gamma', 0.99),
                gae_lambda=method_cfg.get('gae_lambda', 0.95),
                clip_range=method_cfg.get('clip_range', 0.2),
                ent_coef=method_cfg.get('ent_coef', 0.02),
                vf_coef=method_cfg.get('vf_coef', 0.5),
                max_grad_norm=method_cfg.get('max_grad_norm', 0.5),
                tensorboard_log=os.path.join(save_dir, 'tb'),
            )
        elif method == 'dqn':
            model = DQN(
                'MlpPolicy', vec_env, seed=seed, verbose=0, device='cpu',
                learning_rate=method_cfg.get('learning_rate', 1e-4),
                buffer_size=method_cfg.get('buffer_size', 100000),
                batch_size=method_cfg.get('batch_size', 128),
                tau=method_cfg.get('tau', 0.005),
                gamma=method_cfg.get('gamma', 0.99),
                train_freq=method_cfg.get('train_freq', 4),
                gradient_steps=method_cfg.get('gradient_steps', 1),
                learning_starts=method_cfg.get('learning_starts', 5000),
                target_update_interval=method_cfg.get('target_update_interval', 1000),
                exploration_fraction=method_cfg.get('exploration_fraction', 0.2),
                exploration_initial_eps=method_cfg.get('exploration_initial_eps', 1.0),
                exploration_final_eps=method_cfg.get('exploration_final_eps', 0.05),
                tensorboard_log=os.path.join(save_dir, 'tb'),
            )
        else:
            raise ValueError(f"Unknown method: {method}")

    _shutdown_state.update({
        'model': model, 'vec_env': vec_env,
        'save_dir': save_dir, 'method': method,
    })

    t0 = time.time()
    model.learn(
        total_timesteps=total_timesteps,
        callback=[eval_callback, metrics_callback, checkpoint_callback],
        progress_bar=True,
        reset_num_timesteps=not resuming,
    )
    elapsed = time.time() - t0

    model.save(os.path.join(save_dir, f'{method}_final'))
    vec_env.save(os.path.join(save_dir, f'{method}_vecnorm.pkl'))

    ckpt_cleanup = os.path.join(save_dir, 'checkpoint')
    if os.path.isdir(ckpt_cleanup):
        import shutil
        shutil.rmtree(ckpt_cleanup)
        print(f"  Checkpoint cleaned up (training complete)")

    _shutdown_state.update({'model': None, 'vec_env': None})

    print(f"\n  {method.upper()} training complete: {elapsed:.0f}s")
    print(f"  Model saved to {save_dir}")

    vec_env.close()
    eval_env.close()
    return save_dir


def evaluate_baseline(config: dict, baseline: str, seed: int, n_episodes: int = 50):
    """Evaluate a baseline policy."""
    import time as _time
    env = WaypointPlannerEnv(config)
    grid_size = config.get('grid_size', 5)
    n_cells = grid_size * grid_size

    rewards = []
    coverage = []
    survivors = []
    steps = []
    episode_times = []

    for ep in range(n_episodes):
        obs, info = env.reset(seed=seed + ep)
        total_r = 0
        done = False
        ep_start = _time.perf_counter()

        # Lawnmower: generate sequence
        if baseline == 'lawnmower':
            lawnmower_seq = []
            for row in range(grid_size):
                if row % 2 == 0:
                    lawnmower_seq.extend(range(row * grid_size, (row + 1) * grid_size))
                else:
                    lawnmower_seq.extend(range((row + 1) * grid_size - 1, row * grid_size - 1, -1))
            seq_idx = 0

        # Greedy state
        visited = set()

        # TSP: pre-compute nearest-neighbor tour from cell centers
        if baseline == 'tsp':
            nfz_map = env.grid.get_nfz_map()
            non_nfz_cells = [i for i in range(n_cells) if nfz_map[i] < 0.5]
            cell_positions = {i: env.grid.index_to_position(i) for i in non_nfz_cells}

            # Nearest-neighbor heuristic starting from cell nearest to (0,0,0)
            start_pos = np.array([0.0, 0.0, 0.0])
            remaining = set(non_nfz_cells)
            tsp_tour = []

            # Find cell nearest to start position
            current_pos = start_pos
            while remaining:
                best_cell = min(remaining,
                                key=lambda i: np.linalg.norm(current_pos[:2] - cell_positions[i][:2]))
                tsp_tour.append(best_cell)
                current_pos = cell_positions[best_cell]
                remaining.discard(best_cell)
            tsp_idx = 0

        step_count = 0
        while not done:
            if baseline == 'random':
                action = np.random.randint(0, n_cells)
            elif baseline == 'lawnmower':
                action = lawnmower_seq[seq_idx % len(lawnmower_seq)]
                seq_idx += 1
            elif baseline == 'greedy':
                # Get nearest unvisited cell
                pos = env.quad.position
                best_action = 0
                best_dist = float('inf')
                for i in range(n_cells):
                    if i in visited:
                        continue
                    cell_pos = env.grid.index_to_position(i)
                    dist = np.linalg.norm(pos[:2] - cell_pos[:2])
                    if dist < best_dist:
                        best_dist = dist
                        best_action = i
                action = best_action
                visited.add(action)
            elif baseline == 'frontier':
                # Frontier-based exploration (Yamauchi 1997)
                # Frontier = unvisited cell adjacent to at least one visited cell
                coverage_map = env.grid.get_coverage_map()
                nfz_map = env.grid.get_nfz_map()
                pos = env.quad.position

                frontier_cells = []
                for i in range(n_cells):
                    if coverage_map[i] > 0.5 or nfz_map[i] > 0.5:
                        continue  # Skip visited and NFZ cells
                    row_i, col_i = i // grid_size, i % grid_size
                    has_visited_neighbor = False
                    for dr, dc in [(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)]:
                        nr, nc = row_i + dr, col_i + dc
                        if 0 <= nr < grid_size and 0 <= nc < grid_size:
                            ni = nr * grid_size + nc
                            if coverage_map[ni] > 0.5:
                                has_visited_neighbor = True
                                break
                    if has_visited_neighbor:
                        frontier_cells.append(i)

                if not frontier_cells:
                    # No frontiers: go to nearest unvisited cell
                    unvisited = [i for i in range(n_cells)
                                 if coverage_map[i] < 0.5 and nfz_map[i] < 0.5]
                    if unvisited:
                        frontier_cells = unvisited
                    else:
                        frontier_cells = list(range(n_cells))

                # Pick nearest frontier cell
                best_action = frontier_cells[0]
                best_dist = float('inf')
                for i in frontier_cells:
                    cell_pos = env.grid.index_to_position(i)
                    dist = np.linalg.norm(pos[:2] - cell_pos[:2])
                    if dist < best_dist:
                        best_dist = dist
                        best_action = i
                action = best_action
            elif baseline == 'tsp':
                # Follow pre-computed nearest-neighbor tour
                if tsp_idx < len(tsp_tour):
                    action = tsp_tour[tsp_idx]
                    tsp_idx += 1
                else:
                    # Tour exhausted — pick cell 0 as fallback
                    action = 0
            else:
                action = 0

            obs, r, terminated, truncated, info = env.step(action)
            total_r += r
            done = terminated or truncated
            step_count += 1

        ep_time = _time.perf_counter() - ep_start
        rewards.append(total_r)
        coverage.append(info['coverage_ratio'])
        survivors.append(info['survivors_found'])
        steps.append(step_count)
        episode_times.append(ep_time)

    return {
        'baseline': baseline,
        'reward_mean': float(np.mean(rewards)),
        'reward_std': float(np.std(rewards)),
        'reward_values': [float(r) for r in rewards],
        'coverage_mean': float(np.mean(coverage)),
        'coverage_std': float(np.std(coverage)),
        'coverage_values': [float(c) for c in coverage],
        'survivors_mean': float(np.mean(survivors)),
        'survivors_std': float(np.std(survivors)),
        'survivors_values': [float(s) for s in survivors],
        'steps_mean': float(np.mean(steps)),
        'steps_std': float(np.std(steps)),
        'time_per_episode_mean': float(np.mean(episode_times)),
        'time_per_episode_std': float(np.std(episode_times)),
        'time_per_step_mean': float(np.mean([t/s for t, s in zip(episode_times, steps)])),
    }


def train_baselines(config: dict, save_dir: str, seed: int):
    """Evaluate all baselines and save results."""
    print(f"\n{'='*60}")
    print(f"  Evaluating Baselines | seed={seed}")
    print(f"{'='*60}\n")

    os.makedirs(save_dir, exist_ok=True)
    all_results = {}

    for baseline in ['random', 'lawnmower', 'greedy', 'frontier', 'tsp']:
        print(f"  Evaluating {baseline}...")
        results = evaluate_baseline(config, baseline, seed)
        all_results[baseline] = results
        print(f"    Reward: {results['reward_mean']:.2f} +/- {results['reward_std']:.2f}")
        print(f"    Coverage: {results['coverage_mean']*100:.1f}% +/- {results['coverage_std']*100:.1f}%")
        print(f"    Survivors: {results['survivors_mean']:.1f} +/- {results['survivors_std']:.1f}")

    with open(os.path.join(save_dir, 'baseline_results.json'), 'w') as f:
        json.dump(all_results, f, indent=2)

    print(f"\n  Baseline results saved to {save_dir}/baseline_results.json")
    return all_results


def main():
    parser = argparse.ArgumentParser(description='Train waypoint planning agents')
    parser.add_argument('--method', type=str, default='ppo',
                        choices=['ppo', 'dqn', 'baselines', 'all'])
    parser.add_argument('--config', type=str,
                        default='configs/waypoint_single.yaml')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--timesteps', type=int, default=None)
    parser.add_argument('--models-dir', type=str, default='models/waypoint',
                        help='Base directory for saving models')
    parser.add_argument('--resume', action='store_true',
                        help='Resume from checkpoint if available')
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    env_cfg = cfg['env']
    # Merge reward weights into env config for ablation support
    if 'rewards' in cfg:
        env_cfg['rewards'] = cfg['rewards']
    train_cfg = cfg['training']
    if args.timesteps:
        train_cfg['total_timesteps'] = args.timesteps

    base_dir = args.models_dir

    if args.method == 'baselines':
        train_baselines(env_cfg, os.path.join(base_dir, 'baselines'), args.seed)
        return

    if args.method == 'all':
        # Train baselines first
        train_baselines(env_cfg, os.path.join(base_dir, 'baselines'), args.seed)
        methods = ['ppo', 'dqn']
    else:
        methods = [args.method]

    for method in methods:
        save_dir = os.path.join(base_dir, f'{method}_seed_{args.seed}')
        train_method(method, env_cfg, train_cfg, save_dir, args.seed,
                     resume=args.resume)


if __name__ == '__main__':
    main()

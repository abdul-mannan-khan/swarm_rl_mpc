"""
Nonlinear Model Predictive Controller using CasADi + IPOPT.

The NMPC solves:
    min  sum_{k=0}^{N-1} [ (x_k - x_ref)^T Q (x_k - x_ref) + u_k^T R u_k ]
         + (x_N - x_ref)^T Q_f (x_N - x_ref)
    s.t. x_{k+1} = f(x_k, u_k)          (dynamics)
         u_min <= u_k <= u_max            (input constraints)
         x_min <= x_k <= x_max            (state constraints)

Q, R weights are NLP parameters — solver is built ONCE. RL agent can change
weights at each step without rebuilding the solver.
"""

import casadi as ca
import numpy as np
import time
from dataclasses import dataclass


@dataclass
class NMPCParams:
    N: int = 10                # prediction horizon (reduced from 20 for performance)
    dt: float = 0.05           # discretization step (s)
    # Quadrotor parameters (must match dynamics)
    mass: float = 0.027
    g: float = 9.81
    Ixx: float = 1.4e-5
    Iyy: float = 1.4e-5
    Izz: float = 2.17e-5
    # Input bounds
    T_max: float = 0.6
    T_min: float = 0.05
    tau_max: float = 0.005
    # State bounds
    max_angle: float = 1.0     # rad
    max_rate: float = 10.0     # rad/s
    max_vel: float = 3.0       # m/s
    # Default cost weights (12 states + 4 inputs)
    Q_diag: np.ndarray = None  # (12,) state cost
    R_diag: np.ndarray = None  # (4,) input cost
    Q_terminal_scale: float = 5.0  # terminal cost multiplier
    # NFZ constraints
    max_nfz: int = 5           # max number of no-fly zones
    nfz_radius: float = 1.5    # radius of each NFZ
    nfz_margin: float = 0.5    # safety margin around NFZ

    def __post_init__(self):
        if self.Q_diag is None:
            self.Q_diag = np.array([
                10.0, 10.0, 10.0,   # position
                1.0, 1.0, 1.0,      # velocity
                5.0, 5.0, 2.0,      # attitude
                0.5, 0.5, 0.5       # rates
            ])
        if self.R_diag is None:
            self.R_diag = np.array([1.0, 1.0, 1.0, 1.0])


class NMPC:
    """CasADi-based Nonlinear MPC for quadrotor trajectory tracking.

    Q and R are NLP parameters — the solver is built once and weights
    can be changed at each solve() call without rebuilding.

    NFZ (No-Fly Zone) constraints are added as hard constraints:
        (x - nfz_x)^2 + (y - nfz_y)^2 >= (nfz_radius + margin)^2
    """

    STATE_DIM = 12
    INPUT_DIM = 4
    WEIGHT_DIM = 16  # 12 Q + 4 R

    def __init__(self, params: NMPCParams = None):
        self.params = params or NMPCParams()
        self._current_Q = self.params.Q_diag.copy()
        self._current_R = self.params.R_diag.copy()
        # NFZ positions: (max_nfz, 2) array of [x, y] positions
        # Unused NFZs are set far away to disable constraint (1e6, not inf to avoid IPOPT NaN)
        self._nfz_positions = np.full((self.params.max_nfz, 2), 1e6)
        self._build_solver()

    def set_weights(self, Q_diag: np.ndarray, R_diag: np.ndarray):
        """Update cost weights (no solver rebuild needed)."""
        self._current_Q = np.array(Q_diag, dtype=np.float64)
        self._current_R = np.array(R_diag, dtype=np.float64)

    def set_nfz(self, nfz_positions: np.ndarray):
        """Set no-fly zone positions.

        Args:
            nfz_positions: (n_nfz, 2) array of [x, y] positions
        """
        self._nfz_positions = np.full((self.params.max_nfz, 2), 1e6)  # Far away = inactive
        n = min(len(nfz_positions), self.params.max_nfz)
        if n > 0:
            self._nfz_positions[:n] = nfz_positions[:n]

    def _build_dynamics(self):
        """Build CasADi symbolic dynamics."""
        x = ca.SX.sym('x', self.STATE_DIM)
        u = ca.SX.sym('u', self.INPUT_DIM)

        p = self.params
        phi, theta, psi = x[6], x[7], x[8]
        wp, wq, wr = x[9], x[10], x[11]
        T = u[0]

        cphi, sphi = ca.cos(phi), ca.sin(phi)
        cth, sth = ca.cos(theta), ca.sin(theta)
        cpsi, spsi = ca.cos(psi), ca.sin(psi)

        # Velocity derivative
        dvx = T / p.mass * (cpsi * sth * cphi + spsi * sphi)
        dvy = T / p.mass * (spsi * sth * cphi - cpsi * sphi)
        dvz = T / p.mass * (cth * cphi) - p.g

        # Euler angle derivatives (ZYX)
        cth_safe = ca.if_else(ca.fabs(cth) < 1e-6, 1e-6, cth)
        dphi = wp + (wq * sphi + wr * cphi) * sth / cth_safe
        dtheta = wq * cphi - wr * sphi
        dpsi_val = (wq * sphi + wr * cphi) / cth_safe

        # Angular acceleration
        dwp = (u[1] - (p.Izz - p.Iyy) * wq * wr) / p.Ixx
        dwq = (u[2] - (p.Ixx - p.Izz) * wp * wr) / p.Iyy
        dwr = (u[3] - (p.Iyy - p.Ixx) * wp * wq) / p.Izz

        xdot = ca.vertcat(x[3], x[4], x[5], dvx, dvy, dvz,
                          dphi, dtheta, dpsi_val, dwp, dwq, dwr)

        self._f_dynamics = ca.Function('f', [x, u], [xdot])

    def _build_solver(self):
        """Build NLP solver with Q, R, and NFZ positions as parameters."""
        self._build_dynamics()
        p = self.params
        N = p.N

        # Decision variables
        X = ca.SX.sym('X', self.STATE_DIM, N + 1)
        U = ca.SX.sym('U', self.INPUT_DIM, N)

        # Parameters: x0(12) + ref(12*(N+1)) + Q_diag(12) + R_diag(4) + nfz(max_nfz*2)
        n_ref = self.STATE_DIM * (N + 1)
        n_nfz_params = p.max_nfz * 2  # x, y for each NFZ
        n_param = self.STATE_DIM + n_ref + self.STATE_DIM + self.INPUT_DIM + n_nfz_params
        P = ca.SX.sym('P', n_param)

        # Extract parameter blocks
        x0 = P[:self.STATE_DIM]
        ref_flat = P[self.STATE_DIM:self.STATE_DIM + n_ref]
        weights_start = self.STATE_DIM + n_ref
        q_diag = P[weights_start:weights_start + self.STATE_DIM]
        r_diag = P[weights_start + self.STATE_DIM:weights_start + self.STATE_DIM + self.INPUT_DIM]
        nfz_start = weights_start + self.STATE_DIM + self.INPUT_DIM
        nfz_flat = P[nfz_start:nfz_start + n_nfz_params]

        # Cost matrices from parameters
        Q = ca.diag(q_diag)
        R = ca.diag(r_diag)
        Qf = ca.diag(q_diag * p.Q_terminal_scale)

        hover_input = ca.DM([p.mass * p.g, 0.0, 0.0, 0.0])

        cost = 0.0
        g = []
        lbg = []
        ubg = []

        # Initial state constraint
        g.append(X[:, 0] - x0)
        lbg += [0.0] * self.STATE_DIM
        ubg += [0.0] * self.STATE_DIM

        # Minimum distance squared to NFZ (radius + margin)
        min_dist_sq = (p.nfz_radius + p.nfz_margin) ** 2

        for k in range(N):
            ref_k = ref_flat[k * self.STATE_DIM:(k + 1) * self.STATE_DIM]

            x_err = X[:, k] - ref_k
            u_err = U[:, k] - hover_input
            cost += ca.mtimes([x_err.T, Q, x_err]) + ca.mtimes([u_err.T, R, u_err])

            # RK4 dynamics constraint
            x_k, u_k = X[:, k], U[:, k]
            k1 = self._f_dynamics(x_k, u_k)
            k2 = self._f_dynamics(x_k + p.dt / 2 * k1, u_k)
            k3 = self._f_dynamics(x_k + p.dt / 2 * k2, u_k)
            k4 = self._f_dynamics(x_k + p.dt * k3, u_k)
            x_next = x_k + p.dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)

            g.append(X[:, k + 1] - x_next)
            lbg += [0.0] * self.STATE_DIM
            ubg += [0.0] * self.STATE_DIM

            # NFZ avoidance constraints: dist^2 >= min_dist^2
            # For each NFZ, ensure drone stays outside
            for nfz_idx in range(p.max_nfz):
                nfz_x = nfz_flat[nfz_idx * 2]
                nfz_y = nfz_flat[nfz_idx * 2 + 1]
                # Distance squared from drone position (x, y) to NFZ center
                dx = X[0, k] - nfz_x
                dy = X[1, k] - nfz_y
                dist_sq = dx * dx + dy * dy
                # Constraint: dist_sq >= min_dist_sq  =>  dist_sq - min_dist_sq >= 0
                g.append(dist_sq - min_dist_sq)
                lbg += [0.0]      # dist_sq - min_dist_sq >= 0
                ubg += [ca.inf]   # no upper bound

        # Terminal NFZ constraints (state N was not constrained in the loop above)
        for nfz_idx in range(p.max_nfz):
            nfz_x = nfz_flat[nfz_idx * 2]
            nfz_y = nfz_flat[nfz_idx * 2 + 1]
            dx = X[0, N] - nfz_x
            dy = X[1, N] - nfz_y
            dist_sq = dx * dx + dy * dy
            g.append(dist_sq - min_dist_sq)
            lbg += [0.0]
            ubg += [ca.inf]

        # Terminal cost
        ref_N = ref_flat[N * self.STATE_DIM:(N + 1) * self.STATE_DIM]
        x_err_N = X[:, N] - ref_N
        cost += ca.mtimes([x_err_N.T, Qf, x_err_N])

        # Flatten decision variables
        opt_vars = ca.vertcat(ca.reshape(X, -1, 1), ca.reshape(U, -1, 1))

        nlp = {'x': opt_vars, 'f': cost, 'g': ca.vertcat(*g), 'p': P}

        opts = {
            'ipopt.max_iter': 50,              # Reduced from 100
            'ipopt.max_cpu_time': 0.5,         # CRITICAL: 500ms timeout to prevent hangs
            'ipopt.print_level': 0,
            'ipopt.sb': 'yes',
            'print_time': 0,
            'ipopt.warm_start_init_point': 'yes',
            'ipopt.tol': 1e-3,                 # Relaxed from 1e-4 for faster convergence
            'ipopt.acceptable_tol': 1e-2,      # Relaxed from 1e-3
            'ipopt.acceptable_iter': 5,        # Accept solution after 5 acceptable iters
        }

        self._solver = ca.nlpsol('nmpc', 'ipopt', nlp, opts)
        self._n_param = n_param

        # Variable bounds
        n_x_vars = self.STATE_DIM * (N + 1)
        n_u_vars = self.INPUT_DIM * N
        self._n_x_vars = n_x_vars
        self._n_u_vars = n_u_vars

        lbx_state = np.array([
            -np.inf, -np.inf, 0.0,
            -p.max_vel, -p.max_vel, -p.max_vel,
            -p.max_angle, -p.max_angle, -np.inf,
            -p.max_rate, -p.max_rate, -p.max_rate
        ])
        ubx_state = np.array([
            np.inf, np.inf, np.inf,
            p.max_vel, p.max_vel, p.max_vel,
            p.max_angle, p.max_angle, np.inf,
            p.max_rate, p.max_rate, p.max_rate
        ])
        lbx_input = np.array([p.T_min, -p.tau_max, -p.tau_max, -p.tau_max])
        ubx_input = np.array([p.T_max, p.tau_max, p.tau_max, p.tau_max])

        self._lbx = np.concatenate([np.tile(lbx_state, N + 1), np.tile(lbx_input, N)])
        self._ubx = np.concatenate([np.tile(ubx_state, N + 1), np.tile(ubx_input, N)])
        self._lbg = np.array(lbg)
        self._ubg = np.array(ubg)
        self._x0_warm = np.zeros(n_x_vars + n_u_vars)
        # Initialize control warm start at hover thrust
        hover_u = np.array([p.mass * p.g, 0.0, 0.0, 0.0])
        for k in range(N):
            self._x0_warm[n_x_vars + k * self.INPUT_DIM:n_x_vars + (k + 1) * self.INPUT_DIM] = hover_u

    def solve(self, current_state: np.ndarray,
              reference_trajectory: np.ndarray) -> dict:
        """Solve NMPC for one step.

        Args:
            current_state: (12,) current state
            reference_trajectory: (N+1, 12) reference states over horizon

        Returns:
            dict with 'u_opt', 'x_pred', 'cost', 'solve_time', 'success'
        """
        p = self.params
        N = p.N

        # SAFETY: Check for NaN/Inf which cause IPOPT to hang
        if not np.isfinite(current_state).all():
            return self._fallback_result(current_state, 0.0, "NaN in state")

        if not np.isfinite(reference_trajectory).all():
            reference_trajectory = np.nan_to_num(reference_trajectory, nan=0.0, posinf=10.0, neginf=-10.0)

        if not np.isfinite(self._current_Q).all() or not np.isfinite(self._current_R).all():
            return self._fallback_result(current_state, 0.0, "NaN in weights")

        if reference_trajectory.shape[0] < N + 1:
            last = reference_trajectory[-1:]
            pad = np.tile(last, (N + 1 - reference_trajectory.shape[0], 1))
            reference_trajectory = np.concatenate([reference_trajectory, pad])

        # Build parameter vector: x0 + ref + Q_diag + R_diag + nfz_positions
        param = np.concatenate([
            current_state,
            reference_trajectory[:N + 1].flatten(),
            self._current_Q,
            self._current_R,
            self._nfz_positions.flatten(),
        ])

        self._x0_warm[:self.STATE_DIM] = current_state
        # Initialize all warm start states to current_state on first call
        # (prevents z=0 warm start when drone is at z=1.5)
        if abs(self._x0_warm[self.STATE_DIM + 2]) < 1e-6 and abs(current_state[2]) > 0.1:
            for k in range(1, N + 1):
                self._x0_warm[k * self.STATE_DIM:(k + 1) * self.STATE_DIM] = current_state

        t0 = time.perf_counter()
        try:
            sol = self._solver(
                x0=self._x0_warm,
                lbx=self._lbx, ubx=self._ubx,
                lbg=self._lbg, ubg=self._ubg,
                p=param
            )
            solve_time = time.perf_counter() - t0

            opt = np.array(sol['x']).flatten()
            cost = float(sol['f'])

            x_flat = opt[:self._n_x_vars]
            u_flat = opt[self._n_x_vars:]
            X_opt = x_flat.reshape(N + 1, self.STATE_DIM)
            U_opt = u_flat.reshape(N, self.INPUT_DIM)

            # Warm start shift
            self._x0_warm[:self._n_x_vars - self.STATE_DIM] = x_flat[self.STATE_DIM:]
            self._x0_warm[self._n_x_vars - self.STATE_DIM:self._n_x_vars] = x_flat[-self.STATE_DIM:]
            self._x0_warm[self._n_x_vars:self._n_x_vars + self._n_u_vars - self.INPUT_DIM] = u_flat[self.INPUT_DIM:]
            self._x0_warm[-self.INPUT_DIM:] = u_flat[-self.INPUT_DIM:]

            # SAFETY: Check solution for NaN/Inf
            if not np.isfinite(U_opt[0]).all():
                return self._fallback_result(current_state, solve_time, "NaN in solution")

            return {
                'u_opt': U_opt[0],
                'x_pred': X_opt,
                'u_plan': U_opt,
                'cost': cost,
                'solve_time': solve_time,
                'success': True,
            }

        except Exception:
            solve_time = time.perf_counter() - t0
            return self._fallback_result(current_state, solve_time, "solver exception")

    def _fallback_result(self, current_state: np.ndarray, solve_time: float, reason: str = "") -> dict:
        """Return NFZ-aware fallback command when solver fails.

        Instead of just hovering, try to steer away from nearest NFZ.
        """
        p = self.params
        N = p.N

        # Check if near any NFZ and compute escape direction
        drone_pos = current_state[:2]  # x, y position
        min_dist = float('inf')
        escape_dir = np.array([0.0, 0.0])

        for i in range(p.max_nfz):
            nfz_pos = self._nfz_positions[i]
            if nfz_pos[0] < 1e5:  # Valid NFZ (not placeholder)
                diff = drone_pos - nfz_pos
                dist = np.linalg.norm(diff)
                if dist < min_dist and dist < (p.nfz_radius + p.nfz_margin) * 2:
                    min_dist = dist
                    if dist > 0.1:
                        escape_dir = diff / dist  # Unit vector away from NFZ

        # Apply gentle torque to steer away from NFZ
        # tau_x affects roll -> lateral movement
        # tau_y affects pitch -> forward/backward movement
        escape_torque = 0.001  # Small torque to nudge away
        tau_x = escape_dir[1] * escape_torque  # y-escape -> roll
        tau_y = -escape_dir[0] * escape_torque  # x-escape -> pitch

        return {
            'u_opt': np.array([p.mass * p.g, tau_x, tau_y, 0.0]),
            'x_pred': np.tile(current_state, (N + 1, 1)),
            'u_plan': np.tile([p.mass * p.g, tau_x, tau_y, 0], (N, 1)),
            'cost': float('inf'),
            'solve_time': solve_time,
            'success': False,
            'fail_reason': reason,
        }

    def get_weight_dim(self) -> int:
        return self.STATE_DIM + self.INPUT_DIM

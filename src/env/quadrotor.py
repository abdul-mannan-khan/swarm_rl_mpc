"""
12-state nonlinear quadrotor dynamics model.

States:  x = [px, py, pz, vx, vy, vz, phi, theta, psi, p, q, r]
Inputs:  u = [T, tau_x, tau_y, tau_z]  (total thrust + body torques)

Includes:
  - Full nonlinear rigid-body dynamics (Newton-Euler)
  - Configurable Crazyflie-like parameters
  - Wind disturbance injection (body frame)
  - Battery depletion model (linear in thrust)
"""

import numpy as np
from dataclasses import dataclass, field


@dataclass
class QuadrotorParams:
    mass: float = 0.027          # kg (Crazyflie 2.1)
    g: float = 9.81              # m/s^2
    Ixx: float = 1.4e-5          # kg*m^2
    Iyy: float = 1.4e-5
    Izz: float = 2.17e-5
    arm_length: float = 0.046    # m
    k_thrust: float = 3.16e-10   # thrust coeff
    k_drag: float = 7.94e-12     # drag coeff
    T_max: float = 0.6           # N (max total thrust ~ 4 motors)
    T_min: float = 0.0
    tau_max: float = 0.005       # Nm (max torque per axis)
    max_angle: float = 1.0       # rad (~57 deg)
    max_rate: float = 10.0       # rad/s
    drag_coeff: float = 0.0      # linear aero drag


@dataclass
class BatteryModel:
    capacity: float = 250.0      # mAh
    voltage: float = 3.7         # V
    remaining: float = 1.0       # fraction [0, 1]
    # Energy per Newton of thrust per second (empirical)
    drain_rate: float = 0.001    # fraction/s at hover thrust

    def step(self, thrust: float, dt: float, hover_thrust: float):
        """Deplete battery proportional to thrust."""
        normalized_thrust = max(thrust / max(hover_thrust, 1e-6), 0.0)
        self.remaining -= self.drain_rate * normalized_thrust * dt
        self.remaining = max(self.remaining, 0.0)
        return self.remaining

    def reset(self):
        self.remaining = 1.0


class Quadrotor:
    """Nonlinear 12-state quadrotor simulator."""

    # State indices
    PX, PY, PZ = 0, 1, 2
    VX, VY, VZ = 3, 4, 5
    PHI, THETA, PSI = 6, 7, 8
    P, Q, R = 9, 10, 11
    STATE_DIM = 12
    INPUT_DIM = 4

    def __init__(self, params: QuadrotorParams = None, dt: float = 0.01):
        self.params = params or QuadrotorParams()
        self.dt = dt
        self.state = np.zeros(self.STATE_DIM)
        self.battery = BatteryModel()
        self.hover_thrust = self.params.mass * self.params.g

        # Wind field (body frame disturbance force)
        self.wind_force = np.zeros(3)   # [fx, fy, fz] in world frame

    def reset(self, pos: np.ndarray = None, seed: int = None):
        """Reset to initial state."""
        if seed is not None:
            np.random.seed(seed)
        self.state = np.zeros(self.STATE_DIM)
        if pos is not None:
            self.state[:3] = pos
        self.battery.reset()
        return self.state.copy()

    def set_wind(self, force: np.ndarray):
        """Set constant wind disturbance in world frame [N]."""
        self.wind_force = np.array(force, dtype=np.float64)

    def dynamics(self, state: np.ndarray, u: np.ndarray) -> np.ndarray:
        """Compute state derivative: xdot = f(x, u)."""
        p = self.params
        px, py, pz, vx, vy, vz, phi, theta, psi, wp, wq, wr = state
        T, tau_x, tau_y, tau_z = u

        # Clamp inputs
        T = np.clip(T, p.T_min, p.T_max)
        tau_x = np.clip(tau_x, -p.tau_max, p.tau_max)
        tau_y = np.clip(tau_y, -p.tau_max, p.tau_max)
        tau_z = np.clip(tau_z, -p.tau_max, p.tau_max)

        # Trig shorthand
        cphi, sphi = np.cos(phi), np.sin(phi)
        cth, sth = np.cos(theta), np.sin(theta)
        cpsi, spsi = np.cos(psi), np.sin(psi)

        # Position derivative
        dpos = np.array([vx, vy, vz])

        # Thrust in world frame (body z-axis rotated to world)
        thrust_world = T / p.mass * np.array([
            cth * cpsi * sphi + spsi * sth,   # approximate for small angles
            cth * spsi * sphi - cpsi * sth,    # but using full rotation
            cphi * cth
        ])
        # Corrected rotation matrix application
        thrust_world = T / p.mass * np.array([
            (cpsi * sth * cphi + spsi * sphi),
            (spsi * sth * cphi - cpsi * sphi),
            (cth * cphi)
        ])

        gravity = np.array([0.0, 0.0, -p.g])
        drag = -p.drag_coeff * np.array([vx, vy, vz])
        wind_accel = self.wind_force / p.mass

        dvel = thrust_world + gravity + drag + wind_accel

        # Euler angle derivatives from body rates
        # Using ZYX convention
        if abs(cth) < 1e-6:
            cth = 1e-6  # singularity protection
        dphi = wp + (wq * sphi + wr * cphi) * sth / cth
        dtheta = wq * cphi - wr * sphi
        dpsi = (wq * sphi + wr * cphi) / cth

        # Angular acceleration (Euler's equation)
        dwp = (tau_x - (p.Izz - p.Iyy) * wq * wr) / p.Ixx
        dwq = (tau_y - (p.Ixx - p.Izz) * wp * wr) / p.Iyy
        dwr = (tau_z - (p.Iyy - p.Ixx) * wp * wq) / p.Izz

        return np.array([
            dpos[0], dpos[1], dpos[2],
            dvel[0], dvel[1], dvel[2],
            dphi, dtheta, dpsi,
            dwp, dwq, dwr
        ])

    def step(self, u: np.ndarray) -> tuple:
        """Advance one timestep using RK4 integration.

        Returns: (next_state, battery_remaining)
        """
        u = np.array(u, dtype=np.float64)

        # RK4 integration
        k1 = self.dynamics(self.state, u)
        k2 = self.dynamics(self.state + 0.5 * self.dt * k1, u)
        k3 = self.dynamics(self.state + 0.5 * self.dt * k2, u)
        k4 = self.dynamics(self.state + self.dt * k3, u)
        self.state = self.state + (self.dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)

        # Clamp angles and rates
        p = self.params
        self.state[self.PHI] = np.clip(self.state[self.PHI], -p.max_angle, p.max_angle)
        self.state[self.THETA] = np.clip(self.state[self.THETA], -p.max_angle, p.max_angle)
        self.state[self.PSI] = self._wrap_angle(self.state[self.PSI])
        self.state[self.P:self.R+1] = np.clip(
            self.state[self.P:self.R+1], -p.max_rate, p.max_rate
        )

        # Battery depletion
        T_actual = np.clip(u[0], p.T_min, p.T_max)
        batt = self.battery.step(T_actual, self.dt, self.hover_thrust)

        return self.state.copy(), batt

    @staticmethod
    def _wrap_angle(angle: float) -> float:
        return (angle + np.pi) % (2 * np.pi) - np.pi

    @property
    def position(self) -> np.ndarray:
        return self.state[:3].copy()

    @property
    def velocity(self) -> np.ndarray:
        return self.state[3:6].copy()

    @property
    def attitude(self) -> np.ndarray:
        return self.state[6:9].copy()

    @property
    def rates(self) -> np.ndarray:
        return self.state[9:12].copy()

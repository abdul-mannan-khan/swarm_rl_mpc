"""
Coverage grid utility for waypoint-based RL environment.

Divides search area into a grid of cells and tracks which cells have been
visited by drones. Provides observation features and action decoding.

Key features:
- 5x5 grid (25 cells) covering 20m x 20m area (4m x 4m per cell)
- Cell-to-position and position-to-cell conversion
- Multi-drone coverage tracking
- NFZ cell identification
"""

import numpy as np
from dataclasses import dataclass
from typing import Tuple, List, Optional


@dataclass
class GridConfig:
    """Configuration for coverage grid."""
    area_size: float = 20.0      # Total area size in meters
    grid_size: int = 5           # Number of cells per side (5x5 = 25 cells)
    flight_altitude: float = 1.5  # Fixed flight altitude for cell centers

    @property
    def cell_size(self) -> float:
        return self.area_size / self.grid_size

    @property
    def n_cells(self) -> int:
        return self.grid_size * self.grid_size


class CoverageGrid:
    """
    Grid-based coverage tracking for SAR missions.

    The grid divides the search area into cells. RL agents select which cell
    to fly to next, and the NMPC executes the trajectory to reach the cell center.

    Coordinate system:
    - Origin at area center (0, 0)
    - X-axis: left to right (-area_size/2 to +area_size/2)
    - Y-axis: bottom to top (-area_size/2 to +area_size/2)
    - Cell indices: row-major order, (0,0) at bottom-left

    Example for 5x5 grid (20m area):

        Cell indices:          World coordinates (cell centers):
        20 21 22 23 24         (-8,-8) to (8,8) in 4m steps
        15 16 17 18 19
        10 11 12 13 14
         5  6  7  8  9
         0  1  2  3  4
    """

    def __init__(self, config: GridConfig = None):
        self.config = config or GridConfig()
        self.coverage = np.zeros(self.config.n_cells, dtype=np.float32)
        self.nfz_mask = np.zeros(self.config.n_cells, dtype=np.float32)
        self.visit_counts = np.zeros(self.config.n_cells, dtype=np.int32)

        # Precompute cell centers in world coordinates
        self._cell_centers = self._compute_cell_centers()

    def _compute_cell_centers(self) -> np.ndarray:
        """Compute world coordinates of each cell center."""
        centers = np.zeros((self.config.n_cells, 3))
        half = self.config.area_size / 2.0
        cell_size = self.config.cell_size

        for idx in range(self.config.n_cells):
            row, col = self.index_to_rowcol(idx)
            # Cell center in world coordinates
            x = -half + (col + 0.5) * cell_size
            y = -half + (row + 0.5) * cell_size
            z = self.config.flight_altitude
            centers[idx] = [x, y, z]

        return centers

    def reset(self):
        """Reset coverage to initial state."""
        self.coverage.fill(0.0)
        self.visit_counts.fill(0)
        # NFZ mask is kept (set separately)

    def set_no_fly_zones(self, nfz_centers: np.ndarray, nfz_radius: float):
        """
        Mark cells that overlap with no-fly zones.

        Args:
            nfz_centers: (N, 2) array of NFZ center coordinates
            nfz_radius: Radius of each NFZ
        """
        self.nfz_mask.fill(0.0)
        cell_size = self.config.cell_size

        for nfz in nfz_centers:
            for idx in range(self.config.n_cells):
                cell_center = self._cell_centers[idx, :2]
                dist = np.linalg.norm(cell_center - nfz)
                # Mark as NFZ if cell center is within NFZ or close to edge
                if dist < nfz_radius + cell_size * 0.7:
                    self.nfz_mask[idx] = 1.0

    def index_to_rowcol(self, idx: int) -> Tuple[int, int]:
        """Convert flat index to (row, col) coordinates."""
        row = idx // self.config.grid_size
        col = idx % self.config.grid_size
        return row, col

    def rowcol_to_index(self, row: int, col: int) -> int:
        """Convert (row, col) to flat index."""
        return row * self.config.grid_size + col

    def position_to_index(self, position: np.ndarray) -> int:
        """
        Convert world position to cell index.

        Args:
            position: (3,) or (2,) array of world coordinates

        Returns:
            Cell index (0 to n_cells-1), or -1 if outside grid
        """
        x, y = position[0], position[1]
        half = self.config.area_size / 2.0
        cell_size = self.config.cell_size

        # Check bounds
        if x < -half or x > half or y < -half or y > half:
            return -1

        col = int((x + half) / cell_size)
        row = int((y + half) / cell_size)

        # Clamp to valid range
        col = max(0, min(col, self.config.grid_size - 1))
        row = max(0, min(row, self.config.grid_size - 1))

        return self.rowcol_to_index(row, col)

    def index_to_position(self, idx: int) -> np.ndarray:
        """
        Convert cell index to world position (cell center).

        Args:
            idx: Cell index (0 to n_cells-1)

        Returns:
            (3,) array of world coordinates [x, y, z]
        """
        if idx < 0 or idx >= self.config.n_cells:
            raise ValueError(f"Invalid cell index: {idx}")
        return self._cell_centers[idx].copy()

    def action_to_position(self, action: int) -> np.ndarray:
        """
        Convert discrete action (cell selection) to target waypoint.

        Same as index_to_position, but semantic wrapper for RL action decoding.
        """
        return self.index_to_position(action)

    def update_coverage(self, position: np.ndarray,
                        detection_radius: float = None) -> bool:
        """
        Update coverage based on drone position.

        Args:
            position: Current drone position
            detection_radius: Optional radius for coverage (defaults to cell_size/2)

        Returns:
            True if a new cell was covered, False otherwise
        """
        if detection_radius is None:
            detection_radius = self.config.cell_size / 2.0

        idx = self.position_to_index(position)
        if idx < 0:
            return False

        was_covered = self.coverage[idx] > 0.5
        self.coverage[idx] = 1.0
        self.visit_counts[idx] += 1

        return not was_covered

    def update_coverage_multi(self, positions: np.ndarray,
                              detection_radius: float = None) -> int:
        """
        Update coverage for multiple drones.

        Args:
            positions: (N, 3) array of drone positions
            detection_radius: Optional radius for coverage

        Returns:
            Number of newly covered cells
        """
        new_cells = 0
        for pos in positions:
            if self.update_coverage(pos, detection_radius):
                new_cells += 1
        return new_cells

    def get_coverage_map(self) -> np.ndarray:
        """Get coverage as flat array for observation."""
        return self.coverage.copy()

    def get_nfz_map(self) -> np.ndarray:
        """Get NFZ mask as flat array for observation."""
        return self.nfz_mask.copy()

    def get_coverage_ratio(self) -> float:
        """Get fraction of non-NFZ cells that have been covered."""
        valid_cells = self.config.n_cells - np.sum(self.nfz_mask > 0.5)
        if valid_cells == 0:
            return 1.0
        covered = np.sum((self.coverage > 0.5) & (self.nfz_mask < 0.5))
        return covered / valid_cells

    def get_unvisited_cells(self) -> np.ndarray:
        """Get indices of unvisited non-NFZ cells."""
        unvisited = (self.coverage < 0.5) & (self.nfz_mask < 0.5)
        return np.where(unvisited)[0]

    def get_nearest_unvisited(self, position: np.ndarray) -> Optional[int]:
        """
        Get index of nearest unvisited cell from given position.

        Args:
            position: Current position

        Returns:
            Cell index or None if all cells visited
        """
        unvisited = self.get_unvisited_cells()
        if len(unvisited) == 0:
            return None

        distances = np.array([
            np.linalg.norm(position[:2] - self._cell_centers[idx, :2])
            for idx in unvisited
        ])
        return unvisited[np.argmin(distances)]

    def is_valid_action(self, action: int) -> bool:
        """Check if action (cell selection) is valid (not NFZ)."""
        if action < 0 or action >= self.config.n_cells:
            return False
        return self.nfz_mask[action] < 0.5

    def get_valid_actions(self) -> np.ndarray:
        """Get array of valid cell indices (not NFZ)."""
        return np.where(self.nfz_mask < 0.5)[0]

    def get_action_mask(self) -> np.ndarray:
        """
        Get mask for valid actions (1.0 = valid, 0.0 = invalid/NFZ).

        Useful for masked action spaces or action filtering.
        """
        return 1.0 - self.nfz_mask

    def distance_between_cells(self, idx1: int, idx2: int) -> float:
        """Compute distance between two cell centers."""
        pos1 = self._cell_centers[idx1, :2]
        pos2 = self._cell_centers[idx2, :2]
        return np.linalg.norm(pos1 - pos2)

    def get_cell_center_grid(self) -> np.ndarray:
        """Get all cell centers as (grid_size, grid_size, 3) array."""
        return self._cell_centers.reshape(
            self.config.grid_size, self.config.grid_size, 3
        )

    def __repr__(self) -> str:
        coverage_pct = self.get_coverage_ratio() * 100
        n_nfz = int(np.sum(self.nfz_mask > 0.5))
        return (f"CoverageGrid({self.config.grid_size}x{self.config.grid_size}, "
                f"coverage={coverage_pct:.1f}%, nfz_cells={n_nfz})")


def create_grid_from_config(config: dict) -> CoverageGrid:
    """Create CoverageGrid from environment config dict."""
    grid_config = GridConfig(
        area_size=config.get('area_size', 20.0),
        grid_size=config.get('grid_size', 5),
        flight_altitude=config.get('flight_altitude', 1.5),
    )
    return CoverageGrid(grid_config)

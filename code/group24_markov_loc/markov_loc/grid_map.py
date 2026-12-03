"""Occupancy-grid map used by the Markov localiser.

Cell (row, col) follows the ROS ``nav_msgs/OccupancyGrid`` convention:
row 0 is the bottom of the map (smallest y), col 0 is the left (smallest x),
and the centre of cell (row, col) is at
``origin + ((col + 0.5) * res, (row + 0.5) * res)``.
Only maps with zero origin yaw are supported (SLAM Toolbox publishes these).
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

FREE, UNKNOWN, OCCUPIED = 0, -1, 100


@dataclass
class GridMap:
    occupied: np.ndarray      # bool [H, W]
    free: np.ndarray          # bool [H, W]
    resolution: float         # metres per cell
    origin: tuple             # (x0, y0) of the bottom-left corner of cell (0, 0)

    @property
    def height(self) -> int:
        return self.occupied.shape[0]

    @property
    def width(self) -> int:
        return self.occupied.shape[1]

    @property
    def unknown(self) -> np.ndarray:
        return ~(self.occupied | self.free)

    # ------------------------------------------------------------------ io
    @classmethod
    def from_occupancy_values(cls, data, width, height, resolution, origin,
                              occupied_thresh=65, free_thresh=19):
        """Build from the int8 values of a nav_msgs/OccupancyGrid (-1, 0..100)."""
        values = np.asarray(data, dtype=np.int16).reshape(height, width)
        occupied = values >= occupied_thresh
        free = (values >= 0) & (values <= free_thresh)
        return cls(occupied, free, float(resolution), (float(origin[0]), float(origin[1])))

    @classmethod
    def from_yaml(cls, yaml_path: str):
        """Load a map saved by nav2 map_saver (``map.yaml`` + ``map.pgm``)."""
        meta = _read_simple_yaml(yaml_path)
        image_path = os.path.join(os.path.dirname(os.path.abspath(yaml_path)), meta["image"])
        pixels = _read_pgm(image_path)[::-1]          # PGM row 0 is the top
        if int(meta.get("negate", 0)):
            occ_prob = pixels / 255.0
        else:
            occ_prob = (255.0 - pixels) / 255.0
        occupied = occ_prob > float(meta.get("occupied_thresh", 0.65))
        free = occ_prob < float(meta.get("free_thresh", 0.196))
        origin = meta["origin"]
        return cls(occupied, free, float(meta["resolution"]), (float(origin[0]), float(origin[1])))

    # ---------------------------------------------------------- geometry
    def world_to_cell(self, x, y):
        col = np.floor((np.asarray(x) - self.origin[0]) / self.resolution).astype(int)
        row = np.floor((np.asarray(y) - self.origin[1]) / self.resolution).astype(int)
        return row, col

    def cell_to_world(self, row, col):
        x = self.origin[0] + (np.asarray(col) + 0.5) * self.resolution
        y = self.origin[1] + (np.asarray(row) + 0.5) * self.resolution
        return x, y

    def in_bounds(self, row, col):
        row, col = np.asarray(row), np.asarray(col)
        return (row >= 0) & (row < self.height) & (col >= 0) & (col < self.width)

    def raycast(self, x, y, angles, max_range, step=None):
        """Expected range along each ray from (x, y); hits occupied or unknown cells.

        Returns ``max_range`` for rays that leave the map or see nothing.
        """
        step = step or self.resolution * 0.5
        angles = np.asarray(angles, dtype=float)
        ts = np.arange(step, max_range + 1e-9, step)
        px = x + np.cos(angles)[:, None] * ts[None, :]
        py = y + np.sin(angles)[:, None] * ts[None, :]
        row, col = self.world_to_cell(px, py)
        inside = self.in_bounds(row, col)
        blocked = np.ones_like(inside)
        r_c, c_c = np.clip(row, 0, self.height - 1), np.clip(col, 0, self.width - 1)
        blocked = inside & ~self.free[r_c, c_c]
        out = np.full(len(angles), float(max_range))
        has_hit = blocked.any(axis=1)
        first = blocked.argmax(axis=1)
        out[has_hit] = ts[first[has_hit]]
        return out


def _read_pgm(path: str) -> np.ndarray:
    with open(path, "rb") as fh:
        raw = fh.read()
    tokens, pos = [], 0
    while len(tokens) < 4:                     # magic, width, height, maxval
        while raw[pos:pos + 1].isspace():
            pos += 1
        if raw[pos:pos + 1] == b"#":
            pos = raw.index(b"\n", pos) + 1
            continue
        start = pos
        while not raw[pos:pos + 1].isspace():
            pos += 1
        tokens.append(raw[start:pos])
    pos += 1                                   # single whitespace after maxval
    if tokens[0] != b"P5":
        raise ValueError(f"Only binary PGM (P5) is supported, got {tokens[0]!r}")
    width, height = int(tokens[1]), int(tokens[2])
    return np.frombuffer(raw[pos:pos + width * height], dtype=np.uint8).reshape(height, width).astype(float)


def _read_simple_yaml(path: str) -> dict:
    """Parse the flat key: value YAML written by map_saver (no PyYAML needed)."""
    out = {}
    with open(path) as fh:
        for line in fh:
            line = line.split("#", 1)[0].strip()
            if not line or ":" not in line:
                continue
            key, value = (s.strip() for s in line.split(":", 1))
            if value.startswith("["):
                out[key] = [float(v) for v in value.strip("[]").split(",")]
            else:
                out[key] = value
    return out

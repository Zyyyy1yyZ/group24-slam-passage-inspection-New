"""SLAM-consistency guard (used by ros_node and tools/replay_bag.py).

The Markov belief and the SLAM pose are two independent estimates.  When they disagree
(Mahalanobis^2 above the chi-square threshold):

* the published status is never RELIABLE (a confident but inconsistent estimate is the
  dangerous case: Gazebo Scene C, 23 Nov, 95 s of a 180-degree-flipped pose reported as
  RELIABLE with sigma = 5 cm);
* after ``after`` consecutive inconsistent updates the belief is re-initialised around
  the SLAM pose (sigma_xy / sigma_theta below), and the summary records recovery =
  "slam_reanchor" so the episode is visible in the log and in the report.

after = 0 disables the re-anchoring (status downgrade only).
"""
from dataclasses import replace

import numpy as np

DEGRADED = "DEGRADED"


class SlamGuard:
    def __init__(self, after=3, sigma_xy=0.15, sigma_theta=np.deg2rad(15)):
        self.after, self.sigma_xy, self.sigma_theta = after, sigma_xy, sigma_theta
        self.streak = 0
        self.n_reanchor = 0

    def update(self, loc, summary, slam_pose, slam_ok):
        """Returns (summary_to_publish, reanchored: bool)."""
        if slam_ok is not False:
            self.streak = 0
            return summary, False
        self.streak += 1
        if summary.status == "RELIABLE":
            summary = replace(summary, status=DEGRADED)
        if self.after and self.streak >= self.after and slam_pose is not None:
            loc.reset_gaussian(*slam_pose, sigma_xy=self.sigma_xy, sigma_theta=self.sigma_theta)
            self.streak = 0
            self.n_reanchor += 1
            summary = replace(summary, recovery="slam_reanchor")
            return summary, True
        return summary, False

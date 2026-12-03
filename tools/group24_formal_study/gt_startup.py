"""Pure readiness and real-message buffering for the stationary GT startup."""
from collections import deque


def ready_for_checkpoint(gt_count, gt_age_s, tf_ready, matched_pose_publishers):
    return bool(gt_count >= 2 and -0.25 <= gt_age_s <= 2.0 and
                tf_ready and matched_pose_publishers >= 1)


class InitialPoseBuffer:
    def __init__(self, maxlen=10):
        self.messages = deque(maxlen=maxlen)
        self.received = 0
        self.replayed_stamp = None

    def offer(self, stamp, message):
        self.received += 1
        self.messages.append((stamp, message))

    def drain(self, can_use, process, aligned):
        if aligned():
            self.messages.clear()
            return True
        # Prefer the latest real pose when an older startup message predates
        # the available GZ history. No synthetic pose or extra filter update.
        for stamp, message in reversed(self.messages):
            if can_use(stamp):
                process(message)
                if aligned():
                    self.replayed_stamp = stamp
                    self.messages.clear()
                    return True
        return False

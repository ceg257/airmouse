"""Causal P01 baseline candidate. Keep the wrist relaxed during warmup."""
from collections import deque

import numpy as np


class QuietBaseline:
    def __init__(self):
        self.recent = deque(maxlen=48)
        self.value = None

    def step(self, feature):
        self.recent.append(feature)
        if self.value is None:
            if len(self.recent) < 48:
                return None
            self.value = np.median(np.stack(self.recent), axis=0)
        else:
            # Reject bursts before updating. Limit each feature's drift per packet.
            diff = np.asarray(self.recent)[-12:] - self.value
            if np.max(diff[:, 9:18].mean(axis=1)) < .30:
                self.value = self.value + .025 * np.clip(diff.mean(axis=0), -.25, .25)
        return self.value

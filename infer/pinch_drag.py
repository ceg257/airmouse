"""Short pinch toggles a latched left button. No continuous contraction required."""


class DragSwitch:
    # IMU arrives in batches of up to 90 ms. Allow normal packet jitter.
    STREAM_MS = 300

    def __init__(self, lock, emit, clock, log, timeout_ms=15000, fast=False):
        self.lock = lock  # shared reentrant cursor dispatch lock
        self.emit, self.clock, self.log = emit, clock, log
        self.timeout_ms, self.fast = timeout_ms, fast
        self.last_emg = self.last_imu = None
        self.imu_stamp = None
        self.started = None
        self.block_until = 0

    @property
    def active(self):
        with self.lock:
            return self.started is not None

    @property
    def blocks_clicks(self):
        with self.lock:
            return self.started is not None or self.clock() < self.block_until

    def packet(self, imu, stamp):
        # Single TCP writer. Don't stall reception behind an xdotool double click.
        if self.started is not None:
            self.check()
        if imu:
            if self.imu_stamp is not None:
                delta = stamp - self.imu_stamp
                if delta == 0:
                    return
                if not 0 < delta <= 240:
                    self.last_imu = None
                    self.imu_stamp = stamp
                    self.release("imu_gap")
                    return
            self.imu_stamp = stamp
            self.last_imu = self.clock()
        else:
            self.last_emg = self.clock()

    def fresh(self, now):
        return all(t is not None and now - t < self.STREAM_MS
                   for t in (self.last_emg, self.last_imu))

    def check(self):
        # Called by cursor ticks even when TCP stays open without data.
        with self.lock:
            now = self.clock()
            if self.started is not None:
                if not self.fresh(now):
                    self.release("stream_silent")
                elif now - self.started >= self.timeout_ms:
                    self.release("timeout")

    def disconnect(self):
        with self.lock:
            self.last_emg = self.last_imu = None
            self.imu_stamp = None
            self.release("disconnect")

    def toggle(self, stamp, allowed):
        with self.lock:
            now = self.clock()
            if self.started is not None:
                if stamp - self.anchor < .48:
                    self.log("drag_duplicate", anchor_s=stamp)
                    return
                self.release("pinch")
                return
            if now < self.block_until or not self.fresh(now) or not allowed():
                self.log("drag_ignored", anchor_s=stamp, host_ms=now)
                return
            self.started = now
            self.anchor = stamp
            self.quiet = self.votes = 0
            self.armed = False
            try:
                self.emit(True)
            except Exception:
                self.release("down_error")
                raise
            self.log("drag_down", host_ms=now, anchor_s=stamp)

    def release(self, reason):
        with self.lock:
            if self.started is None:
                return
            self.emit(False)  # retain ownership on failure for shutdown retry
            now = self.clock()
            elapsed = now - self.started
            self.started = None
            # Absorb a delayed F1 event for an early release or stale packets.
            self.block_until = now + (1200 if reason != "pinch" else 400)
            self.log("drag_up", reason=reason, host_ms=now, duration_ms=elapsed)

    def observe(self, stamp, onset, pinch):
        """Optional early UP only. A new onset must follow three quiet 40 ms bins."""
        with self.lock:
            if not self.fast or self.started is None:
                return
            dt = stamp - self.anchor
            if not self.armed:
                self.quiet = self.quiet + 1 if onset < .2 and pinch < .3 else 0
                self.armed = self.quiet >= 3
                return
            self.votes = self.votes + 1 if onset >= .8 and pinch >= .65 else 0
            if dt >= .48 and self.votes >= 2:
                self.release("new_onset")

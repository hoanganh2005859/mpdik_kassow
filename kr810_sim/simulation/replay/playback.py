"""Waypoint-indexed playback clock.

It only advances an integer waypoint index and calls back. It never touches MuJoCo dynamics and
never asks a solver for anything — the frames it shows are the recorded ones.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable

BASE_WAYPOINTS_PER_SECOND = 25.0


class Playback:
    def __init__(self, n_waypoints: int, on_frame: Callable[[int], None]) -> None:
        self.n_waypoints = n_waypoints
        self.on_frame = on_frame
        self._index = 0
        self._speed = 1.0
        self._playing = False
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._run, name="playback", daemon=True)
        self._thread.start()

    # -- state -------------------------------------------------------------
    @property
    def index(self) -> int:
        return self._index

    @property
    def playing(self) -> bool:
        return self._playing

    def set_speed(self, speed: float) -> None:
        self._speed = max(0.1, float(speed))

    def set_length(self, n_waypoints: int) -> None:
        with self._lock:
            self.n_waypoints = n_waypoints
            self._index = min(self._index, n_waypoints - 1)

    # -- controls ----------------------------------------------------------
    def play(self) -> None:
        if self._index >= self.n_waypoints - 1:
            self._index = 0
        self._playing = True

    def pause(self) -> None:
        self._playing = False

    def toggle(self) -> None:
        self.pause() if self._playing else self.play()

    def restart(self) -> None:
        self._playing = False
        self.seek(0)

    def seek(self, index: int) -> None:
        with self._lock:
            self._index = max(0, min(int(index), self.n_waypoints - 1))
        self.on_frame(self._index)

    def shutdown(self) -> None:
        self._stop.set()

    # -- loop --------------------------------------------------------------
    def _run(self) -> None:
        while not self._stop.is_set():
            if not self._playing:
                time.sleep(0.03)
                continue
            start = time.perf_counter()
            with self._lock:
                if self._index >= self.n_waypoints - 1:
                    self._playing = False
                    continue
                self._index += 1
                index = self._index
            self.on_frame(index)
            budget = 1.0 / (BASE_WAYPOINTS_PER_SECOND * self._speed)
            elapsed = time.perf_counter() - start
            if elapsed < budget:
                time.sleep(budget - elapsed)

"""Race: racekit's lap, driven one tick at a time.

racekit.run_lap() owns the loop and calls drive(obs) itself. A Gymnasium
environment needs the opposite: the caller asks for one tick at a time.
This file is the loop of run_lap, cut open at the tick. The physics
(_move), the track geometry and the Lap record all come from racekit.

    race = Race(get_track("oval"))
    while not race.done:
        race.step(drive(race.observe()))
    race.lap        # the same Lap that racekit.run_lap would return
"""

import math

from racekit.sim import Lap, TICK, SUBSTEP, CRASH_PENALTY, _move, _read_action, _angle


class Race:
    """One lap of racekit's simulator, driven one tick at a time."""

    def __init__(self, track, max_time=240.0):
        self.track = track
        self.max_time = max_time
        self.lap = Lap(track)
        self.x, self.y = map(float, track.point(0))
        self.heading, self.speed, self.index, self.offset = float(track.heading[0]), 0.0, 0, 0.0
        self.travelled, self.time, self.tick = 0.0, 0.0, 0

    @property
    def done(self):
        return self.lap.finished or self.time >= self.max_time

    def observe(self):
        """The same obs dict that racekit.run_lap gives to drive(obs)."""
        track = self.track
        return {
            "tick": self.tick,
            "time": round(self.time, 2),
            "speed": round(self.speed, 2),
            "index": self.index,
            "progress": round(self.travelled / track.length, 3),
            "offset": round(self.offset, 2),
            "edge": round(track.half - abs(self.offset), 2),
            "heading_error": round(math.degrees(_angle(track.heading[self.index] - self.heading)), 1),
            "x": round(self.x, 2), "y": round(self.y, 2), "heading": round(self.heading, 4),
        }

    def step(self, action):
        """One tick. action = (throttle, steering) or a dict, like drive() returns.
        Returns {"moved": metres along the track, "crash": crash dict or None, "finished": bool}."""
        if self.done:
            raise RuntimeError("the lap is over: make a new Race")
        track, lap = self.track, self.lap
        throttle, steering, say = _read_action(action)
        if say:
            lap.radio.append((self.tick, say))
        for name, value in (("t", self.time), ("x", self.x), ("y", self.y), ("heading", self.heading),
                            ("speed", self.speed), ("index", self.index), ("offset", self.offset),
                            ("throttle", throttle), ("steering", steering)):
            getattr(lap, name).append(value)

        start, crash = self.travelled, None
        for _ in range(round(TICK / SUBSTEP)):
            before = self.travelled
            self.x, self.y, self.heading, self.speed, _ = _move(self.x, self.y, self.heading, self.speed, throttle, steering)
            new_index, self.offset = track.locate(self.x, self.y, self.index)
            self.travelled += ((new_index - self.index + track.n // 2) % track.n - track.n // 2) * 1.0
            self.index = new_index
            self.time += SUBSTEP

            if self.travelled >= track.length:                   # across the line: lap done
                over = (self.travelled - track.length) / max(self.travelled - before, 1e-9)
                lap.time = round(self.time - over * SUBSTEP, 2)
                lap.finished = True
                return {"moved": self.travelled - start, "crash": None, "finished": True}

            if abs(self.offset) > track.half:                    # off the track: crash
                crash = {"time": round(self.time, 2), "index": self.index, "speed": round(self.speed, 1),
                         "corner": track.corner_at(self.index)["id"], "x": self.x, "y": self.y}
                lap.crashes.append(crash)
                self.x, self.y = map(float, track.point(self.index))
                self.heading, self.speed, self.offset = float(track.heading[self.index]), 0.0, 0.0
                self.time += CRASH_PENALTY
                break
        self.tick += 1
        if self.time >= self.max_time:                           # out of time: racekit's rule for the lap time
            lap.time = round(self.time, 2)
        return {"moved": self.travelled - start, "crash": crash, "finished": False}


def run_lap(track, drive, max_time=240.0):
    """racekit.run_lap, rebuilt on Race. Used to check that both give the same lap."""
    race = Race(track, max_time)
    while not race.done:
        race.step(drive(race.observe()))
    return race.lap

"""RaceEnv: racekit as a Gymnasium environment.

    import gymnasium as gym
    import racekit_env
    env = gym.make("racekit/Race-v0", track="oval")
    obs, info = env.reset(seed=0)
    obs, reward, terminated, truncated, info = env.step([1.0, 0.0])    # (throttle, steering)

Action:      [throttle, steering], both -1..+1, exactly what drive(obs) returns in racekit.
Observation: speed, offset, edge, heading error, and the bend of the road ahead, scaled to about -1..+1.
Reward:      metres along the track this tick / 10, minus crash_penalty for a crash.
             More metres per tick = a faster lap.
info["obs"]: racekit's own obs dict, so the drivers in driver/ can drive the env too.
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from racekit import CAR, LAYOUTS, get_track
from .race import Race


class RaceEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 4}

    def __init__(self, track="school", max_time=240.0, crash_penalty=10.0,
                 crash_ends_episode=False, lookahead=(10, 20, 40, 60, 90), render_mode=None):
        if track != "random" and track not in LAYOUTS:
            raise ValueError(f"unknown track {track!r}: use one of {', '.join(LAYOUTS)} or 'random'")
        if render_mode not in (None, *self.metadata["render_modes"]):
            raise ValueError(f"render_mode must be None or 'rgb_array', not {render_mode!r}")
        self.track_name = track
        self.max_time = max_time
        self.crash_penalty = crash_penalty
        self.crash_ends_episode = crash_ends_episode
        self.lookahead = tuple(int(d) for d in lookahead)
        self.render_mode = render_mode
        self._tracks = {}                 # building a track takes a moment: build each one once

        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(-5.0, 5.0, shape=(4 + len(self.lookahead),), dtype=np.float32)
        self.race = None

    @property
    def lap(self):
        """The racekit Lap being recorded: show.lap(env.unwrapped.lap) works."""
        return self.race.lap if self.race else None

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        name = (options or {}).get("track", self.track_name)
        if name == "random":
            name = list(LAYOUTS)[self.np_random.integers(len(LAYOUTS))]
        if name not in self._tracks:
            self._tracks[name] = get_track(name)
        self.race = Race(self._tracks[name], self.max_time)
        raw = self.race.observe()
        return self._vector(raw), self._info(raw)

    def step(self, action):
        if self.race is None:
            raise RuntimeError("call reset() before step()")
        throttle, steering = np.asarray(action, dtype=float).reshape(2)
        result = self.race.step((throttle, steering))
        reward = result["moved"] / 10 - (self.crash_penalty if result["crash"] else -0.05)
        terminated = result["finished"] or (self.crash_ends_episode and result["crash"] is not None)
        truncated = not terminated and self.race.time >= self.max_time
        raw = self.race.observe()
        return self._vector(raw), float(reward), bool(terminated), bool(truncated), self._info(raw)

    def render(self):
        if self.render_mode != "rgb_array" or self.race is None:
            return None
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from racekit import show

        fig = Figure(figsize=(6, 4), dpi=100)
        canvas = FigureCanvasAgg(fig)
        ax = fig.add_subplot()
        if len(self.lap.x) >= 2:
            show._draw_lap(ax, self.lap, labels=True)
        else:
            show._draw_road(ax, self.race.track, labels=True)
        ax.plot(self.race.x, self.race.y, marker="o", ms=6, color=show.ORANGE, zorder=9)
        canvas.draw()
        return np.asarray(canvas.buffer_rgba())[..., :3].copy()

    # ------------------------------------------------------------------ helpers
    def _vector(self, raw):
        track = self.race.track
        ahead = [track.curvature[(raw["index"] + d) % track.n] * 20 for d in self.lookahead]   # + = bend to the right
        vector = [raw["speed"] / CAR["top_speed"], raw["offset"] / track.half, raw["edge"] / track.half,
                  raw["heading_error"] / 180, *ahead]
        return np.clip(np.array(vector, dtype=np.float32), -5.0, 5.0)

    def _info(self, raw):
        lap = self.race.lap
        return {"obs": raw, "track": self.race.track.name, "progress": raw["progress"],
                "crashes": len(lap.crashes), "lap_time": lap.time if self.race.done else None}

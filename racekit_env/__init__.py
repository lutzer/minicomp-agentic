"""racekit_env: the racekit simulator as a Gymnasium environment. racekit itself is not changed.

    import gymnasium as gym
    import racekit_env                        # registers "racekit/Race-v0"
    env = gym.make("racekit/Race-v0", track="oval")

    race.py    Race: one lap, one tick per step()  (no gymnasium needed)
    env.py     RaceEnv: the Gymnasium environment
    check.py   python -m racekit_env.check: same laps as racekit, and the Gymnasium checks
"""

import gymnasium as gym

from .race import Race
from .env import RaceEnv

if "racekit/Race-v0" not in gym.registry:
    gym.register("racekit/Race-v0", entry_point="racekit_env.env:RaceEnv")

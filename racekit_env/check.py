"""Check racekit_env against racekit:  python -m racekit_env.check

1. Race gives exactly the same laps as racekit.run_lap (good, crashing and stuck drivers).
2. RaceEnv passes Gymnasium's own checks.
3. The driver's Hands, driving through the env, set the same lap time as with racekit.run_lap.
4. Random actions end the episode cleanly, and render() returns a picture.
"""

import numpy as np
import gymnasium as gym
from gymnasium.utils.env_checker import check_env

import racekit
from racekit import get_track, LAYOUTS
from driver import CONFIG
from driver.hands import Hands

from . import RaceEnv
from .race import run_lap


def hands_for(track):
    return Hands(track, {corner["id"]: 0.95 for corner in track.corners}, CONFIG)


def same_lap(a, b):
    return (a.time == b.time and a.finished == b.finished and a.crashes == b.crashes
            and a.x == b.x and a.speed == b.speed and a.radio == b.radio)


def check_parity():
    for name in LAYOUTS:
        track = get_track(name)
        drivers = {"hands": hands_for(track).drive,
                   "full throttle": lambda obs: (1.0, 0.0),              # crashes in the first bend, again and again
                   "standing still": lambda obs: (0.0, 0.0)}             # never finishes: runs out of time
        for label, drive in drivers.items():
            ours, theirs = run_lap(track, drive), racekit.run_lap(track, drive)
            assert same_lap(ours, theirs), f"{name}/{label}: {ours} != {theirs}"
            print(f"  same lap  {name:<11} {label:<15} {theirs}")


def check_hands_in_env():
    for name in LAYOUTS:
        track = get_track(name)
        expected = racekit.run_lap(track, hands_for(track).drive)
        env = RaceEnv(track=name)
        hands = hands_for(track)
        _, info = env.reset()
        total, done = 0.0, False
        while not done:
            _, reward, terminated, truncated, info = env.step(hands.drive(info["obs"]))
            total += reward
            done = terminated or truncated
        assert info["lap_time"] == expected.time, f"{name}: env {info['lap_time']} != racekit {expected.time}"
        print(f"  hands in env  {name:<11} lap {info['lap_time']:.2f} s, reward {total:.1f}")


def check_random():
    env = gym.make("racekit/Race-v0", track="random", render_mode="rgb_array")
    env.action_space.seed(1)
    obs, info = env.reset(seed=1)
    steps, done = 0, False
    while not done:
        obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
        assert env.observation_space.contains(obs)
        steps += 1
        done = terminated or truncated
    picture = env.render()
    assert picture.dtype == np.uint8 and picture.ndim == 3 and picture.shape[2] == 3
    print(f"  random actions  {info['track']}: {steps} steps, terminated={terminated}, truncated={truncated}, "
          f"{info['crashes']} crashes, picture {picture.shape}")


if __name__ == "__main__":
    print("1. Race vs racekit.run_lap")
    check_parity()
    print("2. gymnasium check_env")
    check_env(gym.make("racekit/Race-v0", render_mode="rgb_array").unwrapped)
    print("  passed")
    print("3. Hands through the env")
    check_hands_in_env()
    print("4. random actions + render")
    check_random()
    print("all checks passed")

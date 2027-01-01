"""Continuous Journey trajectory planning."""

from gymnasium.envs.registration import register

from .env import TASK, JourneyEnv

register(id=TASK, entry_point="journey_gym:JourneyEnv")
__all__ = ["TASK", "JourneyEnv"]

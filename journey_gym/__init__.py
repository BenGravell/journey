"""Journey's headless Stockholm driving task."""

from gymnasium.envs.registration import register

from .env import ACTIONS, JourneyEnv

register(id="Journey/Stockholm-v0", entry_point="journey_gym:JourneyEnv")

__all__ = ["ACTIONS", "JourneyEnv"]

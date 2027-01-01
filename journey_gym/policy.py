"""Apply the observation's availability mask to every categorical policy call."""

import torch
from stable_baselines3.common.policies import ActorCriticPolicy

from .env import ACTIONS


class JourneyPolicy(ActorCriticPolicy):
    def get_distribution(self, obs):
        features = self.extract_features(obs)
        logits = self.action_net(self.mlp_extractor.forward_actor(features))
        available = obs[..., -len(ACTIONS) :] > 0
        # The terminal observation has no actions. SB3 resets before sampling again.
        logits = logits.masked_fill(~available, torch.finfo(logits.dtype).min)
        return self.action_dist.proba_distribution(action_logits=logits)

    def forward(self, obs, deterministic=False):
        dist = self.get_distribution(obs)
        actions = dist.get_actions(deterministic=deterministic)
        return actions, self.predict_values(obs), dist.log_prob(actions)

    def evaluate_actions(self, obs, actions):
        dist = self.get_distribution(obs)
        return self.predict_values(obs), dist.log_prob(actions), dist.entropy()

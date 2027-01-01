"""Discrete Simple Policy Optimization, Xie et al., https://arxiv.org/abs/2401.16025v9."""

import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3 import PPO
from torch.nn import functional as F


def spo_loss(ratio, advantage, epsilon):
    """Negative of the paper's quadratic surrogate, averaged over a minibatch."""
    if epsilon <= 0:
        raise ValueError("SPO epsilon must be positive")
    penalty = advantage.abs() * (ratio - 1).square() / (2 * epsilon)
    return (penalty - ratio * advantage).mean()


class SPO(PPO):
    """Use SB3's PPO rollout collection and GAE with the SPO policy objective."""

    def train(self):
        if not isinstance(self.action_space, spaces.Discrete):
            raise TypeError("Journey SPO supports discrete actions")
        if self.clip_range_vf is not None:
            raise ValueError("Value clipping is unsupported")
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        epsilon = self.clip_range(self._current_progress_remaining)
        stats = []
        for _ in range(self.n_epochs):
            stop = False
            for batch in self.rollout_buffer.get(self.batch_size):
                values, logp, entropy = self.policy.evaluate_actions(
                    batch.observations, batch.actions.long().flatten()
                )
                advantage = batch.advantages
                if self.normalize_advantage and advantage.numel() > 1:
                    advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
                delta = logp - batch.old_log_prob
                ratio = delta.exp()
                kl = (ratio.detach() - 1 - delta.detach()).mean().item()
                if self.target_kl is not None and kl > 1.5 * self.target_kl:
                    stop = True
                    break
                actor = spo_loss(ratio, advantage, epsilon)
                critic = F.mse_loss(values.flatten(), batch.returns)
                loss = actor + self.vf_coef * critic - self.ent_coef * entropy.mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite SPO objective")
                self.policy.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.policy.parameters(), self.max_grad_norm, error_if_nonfinite=True
                )
                self.policy.optimizer.step()
                stats.append([actor.item(), critic.item(), kl, entropy.mean().item()])
            self._n_updates += 1
            if stop:
                break
        if stats:
            for name, value in zip(
                ("policy_gradient_loss", "value_loss", "approx_kl", "entropy"),
                np.mean(stats, axis=0),
                strict=True,
            ):
                self.logger.record("train/" + name, value)
        self.logger.record("train/epsilon", epsilon)
        self.logger.record("train/n_updates", self._n_updates)

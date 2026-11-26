"""CPU-only behavior and loss tests for the transfer policies."""

import math
import unittest
from unittest.mock import patch

import torch

from training.transfer_models import (
    ENTROPY_COEF,
    GAMMA,
    N_ACTIONS,
    _chained_gae,
    _mean_teammates,
    make_model,
)


class TransferModelsTest(unittest.TestCase):
    def test_rollout_replay_and_update_across_team_sizes(self):
        torch.manual_seed(17)
        for algo in ("seac", "acppo"):
            model = make_model(algo, 7)
            optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
            for n in (2, 4, 6, 1):
                with self.subTest(algo=algo, n=n):
                    obs = torch.randn(3, 2, n, 7)
                    actions, logp, values = (torch.stack(batch) for batch in zip(*map(model.act, obs)))
                    self.assertEqual(actions.shape, (3, 2, n))
                    self.assertEqual(actions.dtype, torch.long)
                    self.assertTrue(((actions >= 0) & (actions < N_ACTIONS)).all())
                    self.assertFalse(logp.requires_grad)
                    replay_logp, replay_values = model.evaluate_actions(obs, actions)
                    torch.testing.assert_close(logp, replay_logp)
                    torch.testing.assert_close(values, replay_values)

                    # Count optimizer steps, in addition to verifying a real update.
                    before = [p.detach().clone() for p in model.parameters()]
                    rewards = torch.randn_like(logp)
                    dones = torch.tensor([[False, False], [True, False], [False, True]])
                    with patch.object(optimizer, "step", wraps=optimizer.step) as step:
                        loss = model.learn(optimizer, obs, actions, logp, rewards, dones, torch.randn_like(obs[0]))
                    self.assertEqual(step.call_count, 1 if algo == "seac" else 2)
                    self.assertIsInstance(loss, float)
                    self.assertTrue(math.isfinite(loss))
                    self.assertTrue(all(torch.isfinite(p).all() for p in model.parameters()))
                    if algo == "seac" and n >= 2:
                        for role in model.roles:
                            self.assertTrue(all(torch.count_nonzero(head[-1].bias.grad) > 0 for head in (role.actor, role.critic)))
                    self.assertTrue(any(not torch.equal(p, old) for p, old in zip(model.parameters(), before)))

    def test_teammate_pool_excludes_self(self):
        encoded = torch.tensor([[[1., 2.], [3., 4.], [5., 6.]]])
        torch.testing.assert_close(_mean_teammates(encoded), torch.tensor([[[4., 5.], [3., 4.], [2., 3.]]]))
        torch.testing.assert_close(_mean_teammates(encoded[:, :1]), torch.zeros(1, 1, 2))

    def test_seac_cross_policy_gradients_use_detached_behavior_ratio_and_source_bootstrap(self):
        model = make_model("seac", 1)
        probs = torch.tensor([[.4, .3, .1, .1, .1], [.1, .5, .2, .1, .1]])
        with torch.no_grad():
            for param in model.parameters():
                param.zero_()
            for role, p, value in zip(model.roles, probs, (2., 5.)):
                role.actor[-1].bias.copy_(p.log())
                role.critic[-1].bias.fill_(value)

        obs = torch.zeros(1, 1, 3, 1)
        actions = torch.tensor([[[0, 1, 2]]])
        old_logp = probs[[0, 1, 0], [0, 1, 2]].log().view_as(actions).requires_grad_()
        rewards = torch.tensor([[[.2, .4, .6]]])
        with patch("torch.nn.utils.clip_grad_norm_"):
            model.learn(torch.optim.SGD(model.parameters(), lr=0.), obs, actions, old_logp,
                        rewards, torch.zeros(1, 1, dtype=torch.bool), obs[0])
        self.assertIsNone(old_logp.grad)
        # Role 0 uses its own two samples at weight 1/2 each and the one
        # role-1 behavior sample at ratio .3/.5. Its target uses role 1's V=5.
        p = probs[0]
        weighted_adv = torch.tensor([.5, .6, .5]) * (rewards.flatten() + GAMMA * torch.tensor([2., 5., 2.]) - 2.)
        score = torch.eye(N_ACTIONS)[:3] - p
        entropy_grad = -p * (p.log() - (p * p.log()).sum())
        expected_actor = (-(weighted_adv[:, None] * score).sum(0) - ENTROPY_COEF * entropy_grad) / 2
        torch.testing.assert_close(model.roles[0].actor[-1].bias.grad, expected_actor)
        torch.testing.assert_close(model.roles[0].critic[-1].bias.grad, -weighted_adv.sum().reshape(1) / 2)

    def test_acppo_prefix_causality(self):
        torch.manual_seed(28)
        model = make_model("acppo", 7)
        obs = torch.randn(2, 6, 7)
        actions = torch.zeros(2, 6, dtype=torch.long)
        changed = actions.clone()
        changed[..., 2] = 1
        _, logits, values = model._chain(obs, actions)
        _, new_logits, new_values = model._chain(obs, changed)
        # A decision itself and all earlier ones cannot see its sampled action.
        torch.testing.assert_close(logits[..., :3, :], new_logits[..., :3, :])
        torch.testing.assert_close(values[..., :3], new_values[..., :3])
        self.assertFalse(torch.allclose(logits[..., 3:, :], new_logits[..., 3:, :]))

    def test_chain_targets_telescope_and_cut_only_on_physical_boundaries(self):
        values = torch.tensor([[[2., 4., 6.], [1., 3., 5.]],
                               [[10., 20., 30.], [4., 8., 16.]],
                               [[7., 9., 11.], [10., 14., 18.]]])
        rewards = torch.tensor([[1., 2.], [3., 4.], [5., 6.]])
        dones = torch.tensor([[False, False], [True, False], [False, True]])
        bootstrap = torch.tensor([8., 99.])
        targets = values + _chained_gae(values, rewards, dones, bootstrap, gamma=.5, gae_lambda=.6)
        expected = torch.tensor([[3.9, 5.14], [3., 7.8], [9., 6.]])
        torch.testing.assert_close(targets, expected.unsqueeze(-1).expand_as(targets))


if __name__ == "__main__":
    unittest.main()

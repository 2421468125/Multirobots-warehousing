"""CPU contract tests for the traffic ACPPO observation, chain and checkpoint."""

import itertools
import math
import unittest
from unittest.mock import patch

import torch
from rware.warehouse import Action

from training.traffic_model import intent_flags
from training.transfer_models import (
    EMBED, TRAFFIC_POLICY_VERSION, _chained_gae, make_checkpoint_model, make_model,
)


GROUPS = tuple(map(''.join, itertools.product('01', repeat=3)))
FORWARD = Action.FORWARD.value
NOOP = Action.NOOP.value


def observations(n, *batch):
    obs = torch.rand(*batch, n, 94)
    obs[..., 90:94] = torch.tensor([
        [0, 1, 1, 1], [2, 1, 1, 1], [1, 0, 1, 1],
        [3, 1, 2, 1], [1, 2, 1, 1], [2, 2, 2, 1],
    ][:n])
    return obs


def enable_nonzero_projections(model):
    with torch.no_grad():
        for proj in (model.alt_projection, model.view_projection, model.actor_intent, model.critic_intent):
            proj.weight.normal_(std=0.2)


class TrafficModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(7)

    def assertOutputClose(self, actual, expected):
        for result, reference in zip(actual, expected):
            torch.testing.assert_close(result, reference, atol=1e-6, rtol=0)

    def test_intent_cases_in_variable_teams(self):
        cases = [
            ('vertex', [0, 1, 1, 1], [2, 1, 1, 1], FORWARD, (1, 0)),
            ('wait', [0, 1, 0, 0], [1, 1, 0, 1], NOOP, (1, 0)),
            ('turn', [0, 1, 0, 0], [1, 1, 0, 1], Action.LEFT.value, (1, 0)),
            ('load', [0, 1, 0, 0], [1, 1, 0, 1], Action.TOGGLE_LOAD.value, (1, 0)),
            ('swap', [0, 1, 1, 1], [1, 1, 0, 1], FORWARD, (0, 1)),
            ('follow', [0, 1, 0, 0], [1, 1, 0, 1], FORWARD, (0, 0)),
            ('statically blocked', [0, 1, 1, 1], [1, 1, 1, 1], FORWARD, (0, 0)),
        ]
        for n in (2, 4, 6):
            obs = torch.zeros(len(cases), n, 94)
            actions = torch.full((len(cases), n), NOOP)
            expected = torch.zeros(len(cases), n, 2)
            for j, (_, first, second, action, flags) in enumerate(cases):
                obs[j, 0, 90:94] = torch.tensor(first)
                obs[j, 1, 90:94] = torch.tensor(second)
                actions[j, 0] = action
                expected[j, 1] = torch.tensor(flags)
            # Later candidates never set a flag for the first decision.
            torch.testing.assert_close(intent_flags(obs, actions), expected)
            # Multiple matching predecessors still set one bit.
            if n >= 4:
                obs = observations(n)
                actions = torch.full((n,), FORWARD)
                torch.testing.assert_close(intent_flags(obs, actions)[2], torch.tensor([1., 0.]))

    def test_seed_alignment_and_legacy_initial_equivalence(self):
        obs = observations(4, 3, 2)
        torch.manual_seed(31)
        legacy = make_model('acppo', 60)
        torch.manual_seed(18)
        sampled = legacy.act(obs[0, ..., :60])
        expected = legacy.evaluate_actions(obs[0, ..., :60], sampled[0])
        initial = None
        for group in GROUPS:
            with self.subTest(group=group):
                torch.manual_seed(31)
                model = make_model('acppo', 94, modules=group)
                state = model.state_dict()
                for name, param in legacy.state_dict().items():
                    self.assertTrue(torch.equal(state[name], param), name)
                if initial is None:
                    initial = state
                self.assertEqual(state.keys(), initial.keys())
                for name, param in initial.items():
                    self.assertTrue(torch.equal(state[name], param), name)
                for proj in (model.alt_projection, model.view_projection, model.actor_intent, model.critic_intent):
                    self.assertIsNone(proj.bias)
                    self.assertEqual(proj.weight.count_nonzero(), 0)
                torch.manual_seed(18)
                self.assertOutputClose(model.act(obs[0]), sampled)
                self.assertOutputClose(model.evaluate_actions(obs[0], sampled[0]), expected)
                self.assertOutputClose((model._bootstrap(obs[-1]),), (legacy._bootstrap(obs[-1, ..., :60]),))

    def test_replayed_behavior_ratios_and_earlier_distributions_are_causal(self):
        for group, n in itertools.product(GROUPS, (2, 4, 6)):
            with self.subTest(group=group, n=n):
                obs = observations(n, 3, 2)
                model = make_model('acppo', 94, modules=group)
                enable_nonzero_projections(model)
                actions, logp, values = map(torch.stack, zip(*map(model.act, obs)))
                replay_logp, replay_values = model.evaluate_actions(obs, actions)
                self.assertOutputClose(((replay_logp - logp).exp(), replay_values), (torch.ones_like(logp), values))
                i = n - 2
                changed = actions.clone()
                # Change whether i publishes its candidate cell; its own decision cannot observe this.
                changed[..., i] = torch.where(actions[..., i] == FORWARD, NOOP, FORWARD)
                _, logits, critic = model._chain(obs, actions)
                _, new_logits, new_critic = model._chain(obs, changed)
                self.assertOutputClose((new_logits[..., :i + 1, :], new_critic[..., :i + 1]),
                                       (logits[..., :i + 1, :], critic[..., :i + 1]))
                self.assertFalse(torch.allclose(logits[..., i + 1:, :], new_logits[..., i + 1:, :]))

    def test_coordinates_only_affect_intent_and_c_does_not_affect_policy(self):
        obs = observations(6, 2)
        actions = torch.full((2, 6), FORWARD)
        translated = obs.clone()
        translated[..., 90:94] += torch.tensor([67, -29, 67, -29])
        irrelevant = translated.clone()
        irrelevant[..., 90:94] = 333
        for v, i in itertools.product('01', repeat=2):
            model = make_model('acppo', 94, modules=v + i + '0')
            enable_nonzero_projections(model)
            c_on = make_model('acppo', 94, modules=v + i + '1')
            c_on.load_state_dict(model.state_dict())
            _, logp, values = model._chain(obs, actions)
            self.assertOutputClose(model._chain(translated, actions)[1:], (logp, values))
            self.assertOutputClose(c_on._chain(obs, actions)[1:], (logp, values))
            if i == '0':
                self.assertOutputClose(model._chain(irrelevant, actions)[1:], (logp, values))
            else:
                self.assertFalse(torch.allclose(model._chain(irrelevant, actions)[1], logp))
            self.assertOutputClose((model._bootstrap(irrelevant),), (model._bootstrap(obs),))

    def test_zero_initialized_projections_receive_first_gradients(self):
        model = make_model('acppo', 94, modules='111')
        obs = observations(6, 2)
        actions = torch.full((2, 6), FORWARD)
        logp, values = model.evaluate_actions(obs, actions)
        (logp.mean() + values.mean()).backward()
        for proj in (model.alt_projection, model.view_projection, model.actor_intent, model.critic_intent):
            self.assertGreater(proj.weight.grad.count_nonzero().item(), 0)
        self.assertEqual(model.ray_encoder[0].weight.grad.count_nonzero(), 0)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        logp, values = model.evaluate_actions(obs, actions)
        (logp.mean() + values.mean()).backward()
        self.assertGreater(model.ray_encoder[0].weight.grad.count_nonzero().item(), 0)

    def test_learn_bootstraps_first_projected_critic_with_zero_prefix_and_intent(self):
        model = make_model('acppo', 94, modules='111')
        enable_nonzero_projections(model)
        obs = observations(4, 3, 2)
        next_obs = observations(4, 2)
        actions, logp, _ = map(torch.stack, zip(*map(model.act, obs)))
        rewards = torch.rand_like(logp)
        dones = torch.tensor([[False, False], [False, True], [True, False]])
        with torch.no_grad():
            z = model._project_obs(next_obs)
            teammate_mean = model.team_encoder(z[..., 1:, :]).mean(-2)
            critic_in = torch.cat((z[..., 0, :], teammate_mean, torch.zeros(2, EMBED)), -1)
            expected = model.critic(critic_in).squeeze(-1)
            self.assertOutputClose((model._bootstrap(next_obs),), (expected,))
            self.assertOutputClose((model.evaluate_actions(next_obs, actions[0])[1][..., 0],), (expected,))
            # Neither a missing projection nor an intent from a nonempty prefix is acceptable.
            base = next_obs[..., :60]
            base_in = torch.cat((base[..., 0, :], model.team_encoder(base[..., 1:, :]).mean(-2), torch.zeros(2, EMBED)), -1)
            self.assertFalse(torch.allclose(model.critic(base_in).squeeze(-1), expected))
            self.assertFalse(torch.allclose(model._critic_value(critic_in, torch.ones(2, 2)), expected))
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        with patch('training.transfer_models._chained_gae', wraps=_chained_gae) as gae:
            loss = model.learn(optimizer, obs, actions, logp, rewards, dones, next_obs)
        self.assertTrue(math.isfinite(loss))
        gae.assert_called_once()
        used = gae.call_args.args[3]
        self.assertFalse(used.requires_grad)
        self.assertOutputClose((used,), (expected,))

    def test_checkpoint_routing_validates_manifest_and_loads_strictly(self):
        model = make_model('acppo', 94, modules='011')
        enable_nonzero_projections(model)
        good = dict(algo='acppo', obs_dim=94, policy_version=TRAFFIC_POLICY_VERSION,
                    modules='011', model=model.state_dict())
        obs = observations(4, 2)
        actions = torch.full((2, 4), FORWARD)
        loaded = make_checkpoint_model(good)
        self.assertOutputClose(loaded.evaluate_actions(obs, actions), model.evaluate_actions(obs, actions))
        for algo in ('seac', 'acppo'):
            legacy = make_model(algo, 60)
            loaded = make_checkpoint_model(dict(algo=algo, obs_dim=60, model=legacy.state_dict()))
            self.assertOutputClose(loaded.evaluate_actions(obs[..., :60], actions),
                                   legacy.evaluate_actions(obs[..., :60], actions))
        bad = [
            good | {'policy_version': 'acppo-traffic-v1', 'obs_dim': 88},
            good | {'policy_version': 'unknown'}, good | {'policy_version': None},
            good | {'obs_dim': 60}, good | {'obs_dim': 94.0}, good | {'algo': 'seac'},
            good | {'modules': 11}, good | {'modules': '11'}, good | {'modules': '21x'},
            {k: v for k, v in good.items() if k != 'modules'},
            {k: v for k, v in good.items() if k != 'policy_version'},
            dict(algo='acppo', obs_dim=88, model=legacy.state_dict()),
        ]
        for ck in bad:
            with self.subTest(manifest={k: v for k, v in ck.items() if k != 'model'}), self.assertRaises(ValueError):
                make_checkpoint_model(ck)
        with self.assertRaisesRegex(RuntimeError, 'Missing key'):
            make_checkpoint_model(good | {'model': legacy.state_dict()})
        with self.assertRaisesRegex(RuntimeError, 'Unexpected key'):
            make_checkpoint_model(good | {'model': good['model'] | {'extra': torch.zeros(1)}})
        with self.assertRaises(ValueError):
            make_model('acppo', 94)
        with self.assertRaises(ValueError):
            make_model('seac', 60, modules='000')
        with self.assertRaises(ValueError):
            make_model('acppo', 60, modules='000')


if __name__ == '__main__':
    unittest.main()

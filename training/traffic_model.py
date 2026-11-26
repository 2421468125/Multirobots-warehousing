"""Traffic v2 policy: local visual features and causal occupancy intent."""

import torch
from torch import nn
from rware.warehouse import Action

if __package__:
    from .transfer_models import ACPPO, HIDDEN, LEGACY_OBS_DIM
else:
    from transfer_models import ACPPO, HIDDEN, LEGACY_OBS_DIM


def _positions(obs):
    cells = obs[..., 90:94].long()
    return cells[..., :2], cells[..., 2:]


def _landings(p, q, actions):
    return torch.where((actions == Action.FORWARD.value).unsqueeze(-1), q, p)


def _conflicts(p, q, prior_p, prior_u, causal=True):
    # Broadcast candidate rows i against predecessor columns j.
    wanted = q.unsqueeze(-2)
    prior_u = prior_u.unsqueeze(-3)
    allowed = (q != p).any(-1, keepdim=True) & causal
    vertex = (wanted == prior_u).all(-1)
    swap = (wanted == prior_p.unsqueeze(-3)).all(-1) & (p.unsqueeze(-2) == prior_u).all(-1)
    return torch.stack(((vertex & allowed).any(-1), (swap & allowed).any(-1)), dim=-1)


def intent_flags(obs, actions):
    """Replay [vertex, swap] per agent from obs[..., N, 94] and actions[..., N]."""
    p, q = _positions(obs)
    index = torch.arange(p.size(-2), device=p.device)
    causal = index[:, None] > index
    return _conflicts(p, q, p, _landings(p, q, actions), causal).to(obs.dtype)


def _online_intents(obs):
    p, q = _positions(obs)
    u = p.clone()

    def before(i, previous_action):
        if i == 0:
            return obs.new_zeros((*obs.shape[:-2], 2))
        # Publish only the most recently sampled action; earlier landings persist.
        u[..., i - 1, :] = _landings(p[..., i - 1, :], q[..., i - 1, :], previous_action)
        return _conflicts(p[..., i:i + 1, :], q[..., i:i + 1, :], p[..., :i, :], u[..., :i, :]).squeeze(-2).to(obs.dtype)

    return before


def _add_intent(head, features, projection, intent):
    if intent is None:
        # No bias: omitting the projection is equivalent to two zero inputs.
        return head(features)
    hidden = head[0](features) + projection(intent)
    for i in range(1, len(head)):
        hidden = head[i](hidden)
    return hidden


class TrafficACPPO(ACPPO):
    def __init__(self, modules):
        # Construct the legacy layers first so paired seeds give the same base policy.
        super().__init__(LEGACY_OBS_DIM)
        self.use_view = modules[0] == "1"
        self.use_intent = modules[1] == "1"
        # C changes only the rewards supplied to learn, not the model.
        self.ray_encoder = nn.Sequential(nn.Linear(6, 8), nn.ReLU())
        self.alt_projection = nn.Linear(4, LEGACY_OBS_DIM, bias=False)
        self.view_projection = nn.Linear(34, LEGACY_OBS_DIM, bias=False)
        self.actor_intent = nn.Linear(2, HIDDEN, bias=False)
        self.critic_intent = nn.Linear(2, HIDDEN, bias=False)
        for projection in (self.alt_projection, self.view_projection, self.actor_intent, self.critic_intent):
            nn.init.zeros_(projection.weight)

    def _project_obs(self, obs):
        z = obs[..., :LEGACY_OBS_DIM] + self.alt_projection(obs[..., 86:90])
        if self.use_view:
            rays = self.ray_encoder(obs[..., 60:84].unflatten(-1, (4, 6))).flatten(-2)
            z = z + self.view_projection(torch.cat((rays, obs[..., 84:86]), dim=-1))
        return z

    def _chain_context(self, obs, actions):
        if not self.use_intent:
            return None, None
        if actions is None:
            return _online_intents(obs), None
        return None, intent_flags(obs, actions)

    def _actor_logits(self, features, intent):
        return _add_intent(self.actor, features, self.actor_intent, intent)

    def _critic_value(self, features, intent):
        return _add_intent(self.critic, features, self.critic_intent, intent).squeeze(-1)

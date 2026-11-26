"""Variable-team PyTorch policies for RWARE's five discrete actions.

SEAC uses two cyclic roles instead of one network per robot. Their actors and
critics are independent, with a shared Deep Sets encoder for teammate features.
ACPPO here is a communicated-action, central-coordinator variant, not a
reproduction of MARLlib ACPPO: the RWARE reference predicts predecessor policy
*distributions* from own observations via a trained belief network. We pool
predecessors' sampled actions instead, and the critic pools team observations
rather than stacking a fixed number of agents. The actor is causal in index
order, not permutation invariant. Only compare results for this variant.

Both use two 64-unit ReLU layers per head, 16-wide observation embeddings,
value/entropy coefficients 0.5/0.01, gamma 0.99, and grad-norm clipping at 0.5.
SEAC averages cross-role samples with coefficient 1 and takes one A2C step.
ACPPO uses 16-wide action messages, GAE lambda 0.95, and two full-batch PPO
updates with clip 0.2. The caller supplies the optimizer and its learning rate.
"""

import torch
from torch import nn


N_ACTIONS = 5
HIDDEN = 64
EMBED = 16
GAMMA = 0.99
VALUE_COEF = 0.5
ENTROPY_COEF = 0.01
MAX_GRAD_NORM = 0.5
GAE_LAMBDA = 0.95
PPO_CLIP = 0.2
PPO_EPOCHS = 2
TRAFFIC_POLICY_VERSION = "acppo-traffic-v2"
TRAFFIC_OBS_DIM = 94
LEGACY_OBS_DIM = 60


def _head(in_dim, out_dim):
    return nn.Sequential(
        nn.Linear(in_dim, HIDDEN), nn.ReLU(),
        nn.Linear(HIDDEN, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, out_dim),
    )


def _mean_teammates(embedding):
    return (embedding.sum(dim=-2, keepdim=True) - embedding) / max(embedding.size(-2) - 1, 1)


def _sample(logp):
    return torch.multinomial(logp.exp().reshape(-1, N_ACTIONS), 1).reshape(logp.shape[:-1])


def _chosen(logp, actions):
    return logp.gather(-1, actions.unsqueeze(-1)).squeeze(-1)


def _entropy(logp):
    return -(logp.exp() * logp).sum(-1)


def _step(model, optimizer, loss):
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
    optimizer.step()


@torch.no_grad()
def _source_returns(rewards, dones, bootstrap):
    """N-step A2C targets; each column keeps its own reward and bootstrap."""
    targets = torch.empty_like(rewards)
    for t in reversed(range(len(rewards))):
        bootstrap = rewards[t] + GAMMA * (~dones[t]).unsqueeze(-1) * bootstrap
        targets[t] = bootstrap
    return targets


class _Role(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.actor = _head(in_dim, N_ACTIONS)
        self.critic = _head(in_dim, 1)


class SEAC(nn.Module):
    def __init__(self, obs_dim):
        super().__init__()
        self.team_encoder = nn.Sequential(nn.Linear(obs_dim, EMBED), nn.ReLU())
        self.roles = nn.ModuleList([_Role(obs_dim + EMBED) for _ in range(2)])

    def _features(self, obs):
        return torch.cat((obs, _mean_teammates(self.team_encoder(obs))), dim=-1)

    def _own_outputs(self, features):
        num_roles = len(self.roles)
        n = features.size(-2)
        logits = features.new_empty((*features.shape[:-1], N_ACTIONS))
        values = features.new_empty(features.shape[:-1])
        for i, role in enumerate(self.roles):
            if i >= n:
                break
            own = features[..., i::num_roles, :]
            logits[..., i::num_roles, :] = role.actor(own)
            values[..., i::num_roles] = role.critic(own).squeeze(-1)
        return logits.log_softmax(-1), values

    @torch.no_grad()
    def act(self, obs):
        logp, values = self._own_outputs(self._features(obs))
        actions = _sample(logp)
        return actions, _chosen(logp, actions), values

    def evaluate_actions(self, obs, actions):
        logp, values = self._own_outputs(self._features(obs))
        return _chosen(logp, actions), values

    def learn(self, optimizer, obs, actions, old_logp, rewards, dones, next_obs):
        num_roles = len(self.roles)
        n = obs.size(-2)
        source_roles = torch.arange(n, device=obs.device) % num_roles
        features = self._features(obs)
        with torch.no_grad():
            _, bootstrap = self._own_outputs(self._features(next_obs))
            targets = _source_returns(rewards, dones, bootstrap)

        losses = []
        for i, role in enumerate(self.roles):
            if i >= n:
                break
            own = source_roles == i
            n_own = len(range(i, n, num_roles))
            logp = role.actor(features).log_softmax(-1)
            chosen = _chosen(logp, actions)
            advantage = targets - role.critic(features).squeeze(-1)
            # pi_i(a_j | o_j) / behavior_j(a_j | o_j). Same-role slots are
            # on-policy; weights are constants in both losses, not objectives.
            with torch.no_grad():
                ratio = torch.where(own, 0.0, chosen - old_logp).exp()
                weights = ratio * torch.where(own, 1 / n_own, 1 / max(n - n_own, 1))
            a2c = -chosen * advantage.detach() + VALUE_COEF * advantage.square()
            entropy = _entropy(logp[..., i::num_roles, :]).mean()
            losses.append((weights * a2c).sum(-1).mean() - ENTROPY_COEF * entropy)
        loss = torch.stack(losses).mean()
        _step(self, optimizer, loss)
        return loss.detach().item()


@torch.no_grad()
def _chained_gae(values, team_rewards, dones, bootstrap, gamma=GAMMA, gae_lambda=GAE_LAMBDA):
    """GAE over serial decisions at each joint environment step.

    Intra-step transitions have reward 0, discount 1 and trace decay 1: no
    environment time passes and their TD errors telescope. The last decision
    gets the team reward and gamma/lambda once per physical step (unlike
    MARLlib's gamma**(1/N) per microstep). A done cuts both bootstrap and
    trace at that last decision only. A continuing batch end bootstraps from
    the first decision at next_obs with an empty prefix and zero future trace.
    """
    advantages = torch.empty_like(values)
    trace = torch.zeros_like(bootstrap)
    for t in reversed(range(len(values))):
        alive = ~dones[t]
        last_value = values[t, ..., -1]
        trace = team_rewards[t] - last_value + gamma * alive * (bootstrap + gae_lambda * trace)
        # Earlier microsteps add V(last) - V(current) to the last trace.
        advantages[t] = trace.unsqueeze(-1) + (last_value.unsqueeze(-1) - values[t])
        trace = advantages[t, ..., 0]
        bootstrap = values[t, ..., 0]
    return advantages


class ACPPO(nn.Module):
    def __init__(self, obs_dim):
        super().__init__()
        self.action_embedding = nn.Embedding(N_ACTIONS, EMBED)
        self.message_context = nn.Linear(EMBED, EMBED, bias=False)
        self.team_encoder = nn.Sequential(nn.Linear(obs_dim, EMBED), nn.ReLU())
        self.actor = _head(obs_dim + EMBED, N_ACTIONS)
        self.critic = _head(obs_dim + 2 * EMBED, 1)

    def _critic_features(self, obs):
        return torch.cat((obs, _mean_teammates(self.team_encoder(obs))), dim=-1)

    def _project_obs(self, obs):
        return obs

    def _chain_context(self, obs, actions):
        # Traffic policies supply either an online intent callback or replay intents.
        return None, None

    def _actor_logits(self, features, intent):
        return self.actor(features)

    def _critic_value(self, features, intent):
        return self.critic(features).squeeze(-1)

    def _bootstrap(self, next_obs):
        first = self._critic_features(self._project_obs(next_obs))[..., 0, :]
        empty_prefix = first.new_zeros((*first.shape[:-1], EMBED))
        return self._critic_value(torch.cat((first, empty_prefix), dim=-1), None)

    def _chain(self, obs, actions=None):
        intent_for, intents = self._chain_context(obs, actions)
        obs = self._project_obs(obs)
        prefix = message_sum = obs.new_zeros((*obs.shape[:-2], EMBED))
        prefixes, sampled, sampled_logp, sampled_intents = [], [], [], []
        n = obs.size(-2)
        for i in range(n):
            prefixes.append(prefix)
            if actions is None:
                intent = None
                if intent_for is not None:
                    intent = intent_for(i, sampled[-1] if i else None)
                    sampled_intents.append(intent)
                actor_in = torch.cat((obs[..., i, :], prefix), dim=-1)
                logp = self._actor_logits(actor_in, intent).log_softmax(-1)
                action = _sample(logp)
                sampled.append(action)
                sampled_logp.append(logp)
            else:
                action = actions[..., i]
            if i + 1 < n:
                # Condition the predecessor's message on its prior causal
                # prefix, then mean-pool all messages available to the next agent.
                message_sum = message_sum + (self.action_embedding(action) + self.message_context(prefix)).tanh()
                prefix = message_sum / (i + 1)
        prefixes = torch.stack(prefixes, dim=-2)
        if actions is None:
            actions = torch.stack(sampled, dim=-1)
            logp = torch.stack(sampled_logp, dim=-2)
            if intent_for is not None:
                intents = torch.stack(sampled_intents, dim=-2)
        else:
            logp = self._actor_logits(torch.cat((obs, prefixes), dim=-1), intents).log_softmax(-1)
        critic_in = torch.cat((self._critic_features(obs), prefixes), dim=-1)
        return actions, logp, self._critic_value(critic_in, intents)

    @torch.no_grad()
    def act(self, obs):
        actions, logp, values = self._chain(obs)
        return actions, _chosen(logp, actions), values

    def evaluate_actions(self, obs, actions):
        _, logp, values = self._chain(obs, actions)
        return _chosen(logp, actions), values

    def learn(self, optimizer, obs, actions, old_logp, rewards, dones, next_obs):
        old_logp = old_logp.detach()
        losses = []
        for epoch in range(PPO_EPOCHS):
            _, logp, values = self._chain(obs, actions)
            if epoch == 0:
                # Freeze GAE targets at rollout parameters for all PPO epochs.
                with torch.no_grad():
                    bootstrap = self._bootstrap(next_obs)
                    # Sum individual contributions, not duplicated team rewards.
                    advantages = _chained_gae(values, rewards.sum(-1), dones, bootstrap)
                    targets = values + advantages
                    advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
            ratio = (_chosen(logp, actions) - old_logp).exp()
            clipped = ratio.clamp(1 - PPO_CLIP, 1 + PPO_CLIP)
            policy_loss = -torch.minimum(ratio * advantages, clipped * advantages).mean()
            value_loss = (values - targets).square().mean()
            loss = policy_loss + VALUE_COEF * value_loss - ENTROPY_COEF * _entropy(logp).mean()
            _step(self, optimizer, loss)
            losses.append(loss.detach())
        return torch.stack(losses).mean().item()


def make_model(algo, obs_dim, modules=None):
    """Build a policy whose .act takes [B,N,F] and returns three [B,N] tensors.

    .learn takes rollout observations [T,B,N,F], actions, behavior log-probs
    and individual rewards [T,B,N], episode boundaries [T,B] (bool), then the
    next observations [B,N,F]. Collect on-policy before each update. N may
    change between rollouts; axis order remains fixed within a rollout.
    """
    if modules is not None or obs_dim == TRAFFIC_OBS_DIM:
        if algo != "acppo" or obs_dim != TRAFFIC_OBS_DIM:
            raise ValueError(f"Traffic modules require ACPPO and obs_dim={TRAFFIC_OBS_DIM}")
        if not isinstance(modules, str) or len(modules) != 3 or set(modules) - {"0", "1"}:
            raise ValueError("Traffic modules must be three bits in V,I,C order (e.g. '000')")
        if __package__:
            from .traffic_model import TrafficACPPO
        else:
            from traffic_model import TrafficACPPO
        return TrafficACPPO(modules)
    if algo == "seac":
        return SEAC(obs_dim)
    if algo == "acppo":
        return ACPPO(obs_dim)
    raise ValueError(f"Unknown transfer algorithm: {algo!r}")


def make_checkpoint_model(ck):
    """Build and strictly load a transfer policy for its stated checkpoint format."""
    algo, obs_dim = ck.get("algo"), ck.get("obs_dim")
    if "policy_version" not in ck:
        if ck.get("modules") is not None:
            raise ValueError("Traffic modules require an explicit checkpoint policy_version")
        expected_dim = LEGACY_OBS_DIM
    elif ck["policy_version"] == TRAFFIC_POLICY_VERSION:
        expected_dim = TRAFFIC_OBS_DIM
    else:
        raise ValueError(f"Unknown checkpoint policy_version: {ck['policy_version']!r}")
    if type(obs_dim) is not int or obs_dim != expected_dim:
        raise ValueError(f"Checkpoint obs_dim {obs_dim!r} does not match expected {expected_dim}")
    model = make_model(algo, obs_dim, modules=ck.get("modules"))
    model.load_state_dict(ck["model"], strict=True)
    return model

"""Batched Torch environment lanes encoded for one SAC-controlled three-phase BESS."""
import torch
from powerflow_torch_environment import MicrogridEnv, TensorAction

from .actions import ActivePowerActions
from .observation import FEATURE_NAMES, calendar_features


def stack_states(states):
    states = list(states)
    if isinstance(states[0], dict):
        return {key: torch.stack([state[key] for state in states]) for key in states[0]}
    return torch.stack(states)


class TorchCollector:
    def __init__(self, trainer, count, scopes, training=False):
        config, scaling = trainer.config, trainer.scaling
        self.trainer = trainer if training else None  # training lanes use the trainer's initial_soc and reward
        self.prices = torch.as_tensor(trainer.case.prices[:, 0], device=trainer.device)
        self.ahead = torch.arange(4, 97, 4, device=trainer.device)
        from ..base import Config as ControllerConfig  # late imports: mpc.replay imports sac.train
        from ..mpc.replay import node_forecast
        loads = node_forecast(trainer.case, trainer.bess, vars(ControllerConfig.controller("mpc")),
                              config.observation_timezone)  # the same node load forecast as the MPC
        self.forecast = torch.as_tensor(loads / scaling.meter_s_kva, device=trainer.device)
        self.env = env = MicrogridEnv(trainer.case, num_envs=count, device=trainer.device,
                                     dtype=getattr(torch, config.dtype), controllers=scopes)
        self.count, self.config, self.scaling, self.actions = count, config, scaling, trainer.actions
        self.target = next(index for index, item in enumerate(env.case.bess) if item.id == config.bess_id)
        bess = env.case.bess[self.target]
        if set(bess.phases) != {1, 2, 3}:
            raise ValueError("SAC requires a three-phase BESS")
        self.phases = torch.as_tensor([phase - 1 for phase in bess.phases], device=env.device)
        network = env.case.network
        self.nodes = [network.nodes.index(f"{bess.bus}.{phase}") for phase in (1, 2, 3)]
        meter = next(index for index, item in enumerate(network.elements)
                     if item.name.lower() == scaling.meter_element.lower())
        element = network.elements[meter]
        positions = range((scaling.meter_terminal - 1) * element.conductors, scaling.meter_terminal * element.conductors)
        by_node = {element.nodes[position]: position for position in positions}
        env.select_observation_branches([meter])
        self.columns = [by_node[node] for node in self.nodes]
        self.ratings = env.sim.diagnostics.ratings[meter, self.columns]
        self.history = torch.zeros((count, config.history_steps, len(FEATURE_NAMES)), device=env.device)
        self.mask = torch.zeros((count, config.history_steps), dtype=torch.bool, device=env.device)
        calendar = calendar_features(env.case.timestamps, config.observation_timezone)
        self.calendar = torch.as_tensor(calendar, device=env.device, dtype=env.dtype)
        self.low = torch.as_tensor(trainer.actions.low, device=env.device, dtype=env.dtype)
        self.high = torch.as_tensor(trainer.actions.high, device=env.device, dtype=env.dtype)
        self.remaining = [0] * count
        base = trainer.base()  # residual actor: base power of each step (kW), observed / BESS kVA
        self.base = None if base is None else torch.as_tensor(base, device=env.device, dtype=env.dtype)
        self.residual, self.rating = trainer.RESIDUAL, bess.config["s_max_kva"]

    def encode(self, obs, selected, *, clear=False):
        env, scaling = self.env, self.scaling
        phasor = obs.voltage_pu[:, self.nodes]
        v = phasor.norm(dim=-1)
        angle = torch.atan2(phasor[..., 1], phasor[..., 0])
        relative = angle[:, 1:] - angle[:, :1]
        angle_features = torch.stack((relative.sin(), relative.cos()), dim=-1).flatten(1)
        branches = obs.branches
        imported = (-branches.power_kva[:, 0, self.columns] / (scaling.meter_s_kva / scaling.meter_phases)
                    ).transpose(1, 2).flatten(1)
        loading = branches.current_amps[:, 0, self.columns].norm(dim=-1) / self.ratings
        a = phasor[:, 0] - (phasor[:, 1] + phasor[:, 2]) / 2
        d = (phasor[:, 1] - phasor[:, 2]) * (3 ** 0.5 / 2)
        s = torch.stack((-d[:, 1], d[:, 0]), dim=-1)
        vuf = 100 * (a - s).norm(dim=-1) / (a + s).norm(dim=-1) / scaling.vuf_ref_pct
        bess = env.case.bess[self.target]
        previous = (obs.previous_bess_pu[:, self.target] * env.base_kva / (bess.config["s_max_kva"] / len(bess.phases))
                    ).transpose(1, 2).flatten(1)
        sample = torch.cat((
            (v - 1) / scaling.voltage_deviation_ref_pu, angle_features, imported, loading,
            vuf[:, None], obs.bess_soc[:, self.target:self.target + 1], previous,
            obs.rates / scaling.price_ref_per_kwh, self.calendar[obs.index],
            self.prices[(obs.index[:, None] + self.ahead).clamp(max=len(self.prices) - 1)] / scaling.price_ref_per_kwh,
            self.forecast[obs.index].to(env.dtype),
            (self.base[obs.index, None] if self.base is not None else torch.zeros_like(vuf[:, None])) / self.rating,
        ), dim=-1).float()
        previous_history = torch.zeros_like(self.history) if clear else self.history
        previous_mask = torch.zeros_like(self.mask) if clear else self.mask
        history = torch.cat((previous_history[:, 1:], sample[:, None]), dim=1)
        mask = torch.nn.functional.pad(previous_mask[:, 1:], (0, 1), value=True)
        self.history = torch.where(selected[:, None, None], history, self.history)
        self.mask = torch.where(selected[:, None], mask, self.mask)

    def _states(self, ids):
        if self.config.flatten:
            return {lane: torch.cat((self.history[lane].flatten(), self.mask[lane])) for lane in ids}
        return {lane: {"history": self.history[lane], "mask": self.mask[lane]} for lane in ids}

    def reset(self, windows, *, full=False):
        """Start lanes on windows. Training stops one step early to keep a valid next state."""
        starts, lengths, mask = [0] * self.count, [1] * self.count, [False] * self.count
        for lane, window in windows.items():
            starts[lane], lengths[lane], mask[lane] = window["start_step"], window["episode_steps"], True
            self.remaining[lane] = lengths[lane] if full else max(1, lengths[lane] - 1)
        soc = self.env.bess.initial_soc.expand(self.count, -1).clone()
        for lane, value in (self.trainer.initial_soc(windows) if self.trainer else {}).items():
            soc[lane, self.target] = value
        obs, info = self.env.reset(start_step=starts, episode_steps=lengths, mask=mask, soc=soc)
        self.encode(obs, info["reset"], clear=True)
        return self._states(windows)

    def correct(self, actions, index):
        """Residual dispatch (lanes, 3, 2) in pu of the network base: the base power split over the phases plus the
        actor's P moved between phases (zero sum) and its Q, each at most RESIDUAL of the phase range."""
        p, q = (self.residual * actions.to(self.env.dtype) * (self.high - self.low) / 2).reshape(len(actions), 2, 3).unbind(1)
        p = p - p.mean(dim=1, keepdim=True) + self.base[index][:, None] / 3 / self.env.base_kva
        return torch.stack((p, q), dim=-1)

    def step(self, ids, actions):
        env = self.env
        lanes = torch.as_tensor(ids, device=env.device)
        dispatch = env.zero_bess.clone()
        before = env.observe()
        if self.base is not None:
            dispatch[lanes[:, None], self.target, self.phases, :] = self.correct(actions, before.index[lanes])
        elif isinstance(self.actions, ActivePowerActions):
            p = actions[:, 0].to(env.dtype) * (self.actions.rating / env.base_kva / len(self.phases))
            dispatch[lanes[:, None], self.target, self.phases, 0] = p[:, None]
        else:
            # Normalized P coordinates followed by Q, in pu of the network base.
            values = self.low + (actions + 1).to(env.dtype) * (self.high - self.low) / 2
            if len(self.low) == 2:
                dispatch[lanes[:, None], self.target, self.phases, :] = values[:, None] / len(self.phases)
            else:
                dispatch[lanes[:, None], self.target, self.phases, :] = values.reshape(len(ids), 2, 3).transpose(1, 2)
        observation, _, terminated, failed, info = env.step(TensorAction(bess=dispatch), full_info=False)
        if failed[lanes].any():
            raise RuntimeError("The Torch environment produced an invalid or nonconvergent transition")
        self.encode(observation, observation.active)
        states = self._states(ids)
        rewards = info["rewards"]["controllers"][self.config.bess_id]
        self.terms = info["rewards"]["terms"][self.config.bess_id]  # raw value of each reward term
        if self.trainer:
            rewards = self.trainer.reward(self, rewards, before, observation, terminated)
        rewards = rewards.tolist()
        terminated, result = terminated.tolist(), []
        for lane in ids:
            self.remaining[lane] -= 1
            ended = terminated[lane]
            truncated = not ended and self.remaining[lane] == 0
            result.append((None if ended else states[lane], rewards[lane], ended, truncated))
        # Truncated lanes keep a valid next observation for bootstrapping until their next reset.
        env.deactivate([lane for lane in ids if not self.remaining[lane]])
        return result

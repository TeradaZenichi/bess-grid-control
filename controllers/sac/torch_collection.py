"""Tensor collection for the validated three-phase BESS policy contract."""
import numpy as np
import torch

from .actions import ActivePowerActions
from .observation import FEATURE_NAMES


class TorchCollector:
    def __init__(self, trainer, count, scopes):
        try:
            from powerflow_torch_environment import MicrogridEnv, TensorAction
        except ModuleNotFoundError as error:
            if error.name != "powerflow_torch_environment":
                raise
            raise ModuleNotFoundError("Install the Torch environment with pip install -e ./torch_environment") from error

        config, scaling, encoder = trainer.config, trainer.scaling, trainer.observations
        if config.observe_evse or set(config.extra_features) != {"grid", "branches"}:
            raise ValueError("Torch SAC requires the grid/branches feature contract without EVSE features")
        if config.dtype not in {"float32", "float64"}:
            raise ValueError("Torch environment dtype must be float32 or float64")
        self.tensor_action = TensorAction
        self.env = env = MicrogridEnv(config.case_path, num_envs=count, device=trainer.device,
                                     dtype=getattr(torch, config.dtype), controllers=scopes)
        self.count, self.config = count, config
        self.actions = trainer.actions
        self.scaling = scaling
        self.bus = config.bus or encoder.bus
        self.target = next(index for index, item in enumerate(env.case.bess) if item.id == config.bess_id)
        device = env.case.bess[self.target]
        if set(device.phases) != {1, 2, 3} or self.bus.lower() != device.bus:
            raise ValueError("Torch SAC requires all three phases at the controlled BESS bus")
        self.phases = torch.as_tensor([phase - 1 for phase in device.phases], device=env.device)
        self.nodes = [env.case.network.nodes.index(f"{self.bus.lower()}.{phase}") for phase in (1, 2, 3)]
        network = env.case.network
        meter = next(index for index, item in enumerate(network.elements)
                     if item.name.lower() == scaling.meter_element.lower())
        element = network.elements[meter]
        positions = range((scaling.meter_terminal - 1) * element.conductors,
                          scaling.meter_terminal * element.conductors)
        by_node = {element.nodes[position]: position for position in positions}
        env.select_observation_branches([meter])
        self.columns = [by_node[node] for node in self.nodes]
        ratings = env.sim.diagnostics.ratings[meter, self.columns]
        if not torch.isfinite(ratings).all():
            raise ValueError("The selected SAC meter requires thermal ratings on all phases")
        self.ratings = ratings
        self.history = torch.zeros((count, config.history_steps, len(FEATURE_NAMES)), device=env.device,
                                   dtype=torch.float32)
        self.mask = torch.zeros((count, config.history_steps), dtype=torch.bool, device=env.device)
        calendar = np.stack([encoder._calendar(timestamp.to_pydatetime()) for timestamp in env.case.timestamps])
        self.calendar = torch.as_tensor(calendar, device=env.device, dtype=env.dtype)
        self.low = torch.as_tensor(trainer.actions.low, device=env.device, dtype=env.dtype)
        self.high = torch.as_tensor(trainer.actions.high, device=env.device, dtype=env.dtype)
        self.remaining = [0] * count
        self.ends = [0] * count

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

    def reset(self, windows):
        starts, lengths, mask = [0] * self.count, [1] * self.count, [False] * self.count
        for lane, window in windows.items():
            starts[lane], lengths[lane], mask[lane] = window["start_step"], window["episode_steps"], True
            self.remaining[lane] = max(1, lengths[lane] - 1)
            self.ends[lane] = lengths[lane]
        obs, info = self.env.reset(start_step=starts, episode_steps=lengths, mask=mask)
        self.encode(obs, info["reset"], clear=True)
        return self._states(windows)

    @torch.no_grad()
    def sample(self, states, actor, total):
        values = list(states.values())
        warmup = min(len(values), max(0, self.config.warmup_steps - total))

        def batch(items):
            if isinstance(items[0], dict):
                return {key: torch.stack([item[key] for item in items]) for key in items[0]}
            return torch.stack(items)

        actions = []
        if warmup:
            latent = np.stack([self.actions.action_space.sample() for _ in range(warmup)])
            initial = torch.as_tensor(latent, device=self.env.device)
            actions.append(actor.project(batch(values[:warmup]), initial))
        if warmup < len(values):
            action, _ = actor(batch(values[warmup:]))
            actions.append(action)
        return torch.cat(actions)

    def step(self, ids, actions):
        env = self.env
        lanes = torch.as_tensor(ids, device=env.device)
        dispatch = env.zero_bess.clone()
        if isinstance(self.actions, ActivePowerActions):
            p = actions[:, 0].to(env.dtype) * (self.actions.rating / env.base_kva / len(self.phases))
            dispatch[lanes[:, None], self.target, self.phases, 0] = p[:, None]
        else:
            # The reference maps the normalized action in float64 using
            # P coordinates followed by Q, then applies pu at the device.
            values = self.low + (actions + 1).to(env.dtype) * (self.high - self.low) / 2
            if len(self.low) == 2:
                dispatch[lanes[:, None], self.target, self.phases, :] = values[:, None] / len(self.phases)
            else:
                dispatch[lanes[:, None], self.target, self.phases, :] = values.reshape(len(ids), 2, 3).transpose(1, 2)
        observation, _, _, failed, info = env.step(self.tensor_action(bess=dispatch), full_info=False)
        if failed[lanes].any():
            raise RuntimeError("The Torch collector encountered an invalid or nonconvergent transition")
        self.encode(observation, observation.active)
        states = self._states(ids)
        rewards = info["rewards"]["controllers"][self.config.bess_id]
        result = []
        for lane in ids:
            self.remaining[lane] -= 1
            finished = self.remaining[lane] == 0
            terminated = finished and self.ends[lane] == 1
            truncated = finished and not terminated
            result.append((None if terminated else states[lane], rewards[lane], terminated, truncated))
        # Truncation leaves a valid next observation for bootstrapping. Freeze
        # completed lanes until the next queued reset.
        env.deactivate([lane for lane in ids if not self.remaining[lane]])
        return result

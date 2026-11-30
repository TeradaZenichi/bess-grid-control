"""Device-resident chronological replay with the reference sampling contract."""
from copy import copy

import torch


class TorchReplayBuffer:
    def __init__(self, config, observation, action_size, *, device, data=None):
        self.capacity, self.nsteps = config.replay_buffer_size, config.nsteps
        if type(self.nsteps) is not int or not 1 <= self.nsteps <= self.capacity:
            raise ValueError("nsteps must be an integer between 1 and each replay capacity")
        self.gamma, self.batch_size = config.gamma, config.batch_size
        self.history_steps, self.flatten = config.history_steps, config.flatten
        self.device = torch.empty((), device=device).device
        self.generator = torch.Generator(device=self.device).manual_seed(config.seed)
        self.total = self.episode = self.episode_start = 0
        self.slots = self.capacity + self.history_steps - 1
        features = torch.as_tensor(self._latest(observation)).numel()
        self.data = data if data is not None else self._allocate(self.slots, features, action_size, self.device)
        self.offsets = torch.arange(self.history_steps - 1, -1, -1, device=self.device)

    @staticmethod
    def _allocate(slots, features, action_size, device):
        return {
            "state": torch.empty((slots, features), dtype=torch.float32, device=device),
            "next_state": torch.empty((slots, features), dtype=torch.float32, device=device),
            "action": torch.empty((slots, action_size), dtype=torch.float32, device=device),
            "reward": torch.empty((slots, 1), dtype=torch.float32, device=device),
            "terminated": torch.empty((slots, 1), dtype=torch.bool, device=device),
            "truncated": torch.empty((slots, 1), dtype=torch.bool, device=device),
            "episode": torch.full((slots,), -1, dtype=torch.long, device=device),
        }

    def _latest(self, observation):
        if isinstance(observation, dict):
            return observation["history"][-1]
        return observation[:-self.history_steps].reshape(self.history_steps, -1)[-1]

    def __len__(self):
        pending = min(self.nsteps - 1, self.total - self.episode_start)
        return min(self.total, self.capacity) - pending

    def start_episode(self):
        self.episode += 1
        self.episode_start = self.total

    def add(self, state, action, reward, next_state, terminated, truncated):
        slot = self.total % self.slots
        self.data["state"][slot] = self._latest(state)
        self.data["next_state"][slot] = 0 if next_state is None and terminated else self._latest(next_state)
        for key, value in (("action", action), ("reward", reward), ("terminated", terminated),
                           ("truncated", truncated), ("episode", self.episode)):
            self.data[key][slot] = value
        self.total += 1
        if terminated or truncated:
            self.start_episode()

    def _history(self, indices, slots, data, physical, retained):
        history_indices = indices[:, None] - self.offsets
        history_slots = physical(history_indices)
        episode = data["episode"]
        mask = (history_indices >= retained) & (episode[history_slots] == episode[slots, None])
        return torch.where(mask[..., None], data["state"][history_slots], 0), mask

    def _encode(self, history, mask):
        if self.flatten:
            return torch.cat((history.flatten(1), mask), dim=-1)
        return {"history": history, "mask": mask}

    def sample(self, batch_size=None):
        oldest = max(0, self.total - self.capacity)
        indices = torch.randint(oldest, oldest + len(self), (self.batch_size if batch_size is None else batch_size,),
                                generator=self.generator, device=self.device)
        return self._sample_indices(indices)

    def _sample_indices(self, indices):
        return self._gather(indices, self.data, self.slots, 0, self.total)

    def _gather(self, indices, data, sizes, offsets, total):
        def physical(logical):
            if logical.ndim == 2 and isinstance(sizes, torch.Tensor):
                return logical.remainder(sizes[:, None]) + offsets[:, None]
            return logical.remainder(sizes) + offsets

        retained = max(0, total - sizes) if isinstance(total, int) else (total - sizes).clamp_min(0)[:, None]
        slots = physical(indices)
        end = indices
        reward = data["reward"][slots]
        discount = torch.full_like(reward, self.gamma)
        for _ in range(1, self.nsteps):
            current, following = physical(end), physical(end + 1)
            advance = ((end + 1 < total) & ~data["terminated"][current, 0]
                       & ~data["truncated"][current, 0]
                       & (data["episode"][following] == data["episode"][current]))
            reward = reward + torch.where(advance[:, None], discount * data["reward"][following], 0)
            discount = torch.where(advance[:, None], discount * self.gamma, discount)
            end = end + advance.long()
        last = physical(end)
        history, mask = self._history(indices, slots, data, physical, retained)
        final_history, final_mask = (history, mask) if self.nsteps == 1 else self._history(
            end, last, data, physical, retained
        )
        next_history = torch.cat((final_history[:, 1:], data["next_state"][last, None]), dim=1)
        next_mask = torch.nn.functional.pad(final_mask[:, 1:], (0, 1), value=True)
        terminated = data["terminated"][last]
        return {
            "terminated": terminated, "truncated": data["truncated"][last],
            "action": data["action"][slots], "reward": reward, "discount": torch.where(terminated, 0, discount),
            "state": self._encode(history, mask), "next_state": self._encode(next_history, next_mask),
        }

    @property
    def memory_bytes(self):
        return sum(values.numel() * values.element_size() for values in self.data.values())


class TorchReplayPool:
    """Independent lane rings in shared storage, sampled in one batch."""

    def __init__(self, config, observation, action_size, count, *, device):
        capacities = [(config.replay_buffer_size + lane) // count for lane in range(count)]
        sizes = [capacity + config.history_steps - 1 for capacity in capacities]
        features = observation["history"].shape[-1] if isinstance(observation, dict) else (
            len(observation) // config.history_steps - 1
        )
        self.data = TorchReplayBuffer._allocate(sum(sizes), features, action_size, device)
        self.buffers, offsets = [], []
        start = 0
        for lane, (capacity, size) in enumerate(zip(capacities, sizes)):
            settings = copy(config)
            settings.replay_buffer_size = capacity
            settings.seed += lane
            view = {name: values[start:start + size] for name, values in self.data.items()}
            self.buffers.append(TorchReplayBuffer(settings, observation, action_size, device=device, data=view))
            offsets.append(start)
            start += size
        self.first = self.buffers[0]
        self.offsets = torch.as_tensor(offsets, device=device)
        self.sizes = torch.as_tensor(sizes, device=device)
        self.capacities = torch.as_tensor(capacities, device=device)

    def __getitem__(self, lane):
        return self.buffers[lane]

    def sample(self, eligible):
        first = self.first
        drawn = torch.randint(sum(eligible), (first.batch_size,), generator=first.generator, device=first.device)
        return self._sample_indices(drawn, eligible)

    def _sample_indices(self, drawn, eligible):
        counts, totals = torch.as_tensor([eligible, [buffer.total for buffer in self.buffers]],
                                          device=self.first.device).unbind()
        ends = counts.cumsum(0)
        lane = torch.bucketize(drawn, ends, right=True)
        oldest = (totals - self.capacities).clamp_min(0)
        indices = drawn - (ends - counts)[lane] + oldest[lane]
        return self.first._gather(indices, self.data, self.sizes[lane], self.offsets[lane], totals[lane])

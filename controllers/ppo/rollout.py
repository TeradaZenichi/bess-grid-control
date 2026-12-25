"""On-policy transitions of all lanes in collection order, emptied by each PPO update."""
import torch

from ..common.torch_collection import stack_states


def select(states, index):
    return {key: values[index] for key, values in states.items()} if isinstance(states, dict) else states[index]


class Rollout:
    memory_bytes = 0  # nothing preallocated; one rollout lives between two updates

    def __init__(self, config):
        self.gamma, self.items = config.gamma, []

    def __len__(self):
        return len(self.items)

    def add(self, lane, state, action, reward, next_state, terminated, truncated):
        """A terminated step has no next state: its own state stands in, under a zero discount."""
        self.items.append((lane, state, action, reward, state if next_state is None else next_state,
                           terminated, truncated))

    def batch(self, device):
        lanes, states, actions, rewards, next_states, terminated, truncated = zip(*self.items)
        self.items = []
        terminated = torch.as_tensor(terminated, device=device)[:, None]
        rewards = torch.stack([torch.as_tensor(reward, dtype=torch.float32, device=device) for reward in rewards])
        return {"lane": list(lanes), "state": stack_states(states), "next_state": stack_states(next_states),
                "action": torch.stack(actions), "reward": rewards.reshape(len(lanes), -1), "terminated": terminated,
                "truncated": torch.as_tensor(truncated, device=device)[:, None],
                "discount": torch.where(terminated, 0., self.gamma)}

"""Available neural architectures: hpo(trial) gives the sampled settings; the output layer is the last module."""
from .mlp import MLP
from .gru import GRU

ARCHITECTURES = {"mlp": MLP, "gru": GRU}

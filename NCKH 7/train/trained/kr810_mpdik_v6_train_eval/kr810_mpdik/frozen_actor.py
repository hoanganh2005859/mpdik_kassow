"""Forward-only PPO actor for KR810-MPDIK-V6 (V6 prompt section 7).

``FrozenPPOActor`` reproduces exactly the actor half of the SB3 ``ActorCriticPolicy`` used to
train this method's checkpoints -- ``policy_net`` (the ``pi`` branch of ``MlpExtractor``) plus
``action_net`` (the linear layer producing the Gaussian mean action) -- with the observation's
flatten step made explicit. Nothing here needs ``stable_baselines3`` or ``torch.optim``: this
module imports only ``torch``, so it can be used standalone (no training code, no critic, no
sampling distribution) wherever only a deterministic forward pass is required.

Architecture (current config: ``actor_hidden_layers = [512, 512]``, ``activation = tanh``)::

    observation_20d (float32, shape (20,) or (batch, 20))
      -> Flatten (no parameters; a Box(20,) observation is already flat)
      -> Linear(20, 512) -> Tanh
      -> Linear(512, 512) -> Tanh
      -> Linear(512, 7)                      # action_net: the Gaussian mean, no activation
      -> clip to [-1, 1]^7                   # matches SB3's own predict(): the DiagGaussian
                                              # distribution is never squashed (use_sde=False),
                                              # so SB3 clips the raw mean with np.clip, never an
                                              # extra Tanh on the action itself.

This must track ``model.predict(obs, deterministic=True)`` exactly for a non-squashed
``ActorCriticPolicy`` -- if a future config ever sets ``use_sde=True`` (squashed output), this
module must be updated together with the parity check in ``scripts/export_frozen_actor.py``,
never assumed to still match silently.
"""

from typing import List

import torch
import torch.nn as nn

_ACTIVATIONS = {"tanh": nn.Tanh, "relu": nn.ReLU, "elu": nn.ELU, "gelu": nn.GELU}


def _activation_class(name: str):
    name = str(name).lower()
    if name not in _ACTIVATIONS:
        raise ValueError(f"unsupported activation {name!r}; known: {sorted(_ACTIVATIONS)}")
    return _ACTIVATIONS[name]


def _build_policy_net(observation_dim: int, hidden_layers: List[int], activation: str) -> nn.Sequential:
    activation_cls = _activation_class(activation)
    layers: List[nn.Module] = []
    in_features = observation_dim
    for out_features in hidden_layers:
        layers.append(nn.Linear(in_features, out_features))
        layers.append(activation_cls())
        in_features = out_features
    return nn.Sequential(*layers)


class FrozenPPOActor(nn.Module):
    """Deterministic forward-only actor: ``observation_20d -> action_7d`` in ``[-1, 1]^7``.

    Holds only the actor's own weights (``policy_net`` + ``action_net``) -- no critic, no
    optimizer state, no sampling distribution. ``forward()`` is the only entry point and never
    calls anything resembling ``.learn()`` / ``optimizer.step()``.
    """

    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        hidden_layers: List[int],
        activation: str = "tanh",
        action_low: float = -1.0,
        action_high: float = 1.0,
    ) -> None:
        super().__init__()
        self.observation_dim = int(observation_dim)
        self.action_dim = int(action_dim)
        self.hidden_layers = list(int(h) for h in hidden_layers)
        self.activation = str(activation)
        self.action_low = float(action_low)
        self.action_high = float(action_high)

        self.flatten = nn.Flatten(start_dim=1)  # FlattenExtractor equivalent: no parameters
        self.policy_net = _build_policy_net(self.observation_dim, self.hidden_layers, self.activation)
        last_hidden = self.hidden_layers[-1] if self.hidden_layers else self.observation_dim
        self.action_net = nn.Linear(last_hidden, self.action_dim)

    def forward(self, observation_20d: torch.Tensor) -> torch.Tensor:
        x = observation_20d
        if x.dim() == 1:
            x = x.unsqueeze(0)
            squeeze_back = True
        else:
            squeeze_back = False
        x = self.flatten(x)  # no parameters; a no-op on an already-flat (batch, 20) observation
        latent = self.policy_net(x)
        mean_action = self.action_net(latent)
        action = torch.clamp(mean_action, self.action_low, self.action_high)
        return action.squeeze(0) if squeeze_back else action

    def architecture_dict(self) -> dict:
        return {
            "observation_dim": self.observation_dim,
            "action_dim": self.action_dim,
            "hidden_layers": list(self.hidden_layers),
            "activation": self.activation,
            "action_low": self.action_low,
            "action_high": self.action_high,
            "feature_extractor": "flatten_no_parameters",
            "layers": [
                "Flatten (no parameters)",
                *[
                    f"Linear({self.observation_dim if i == 0 else self.hidden_layers[i - 1]}, {h}) -> "
                    f"{self.activation.capitalize()}"
                    for i, h in enumerate(self.hidden_layers)
                ],
                f"Linear({self.hidden_layers[-1] if self.hidden_layers else self.observation_dim}, "
                f"{self.action_dim})  # action_net, no activation",
                f"clip to [{self.action_low}, {self.action_high}]^{self.action_dim}  # outside the "
                "network, matching SB3's own predict()",
            ],
        }


def build_frozen_actor_from_sb3(model) -> FrozenPPOActor:
    """Build a :class:`FrozenPPOActor` whose weights are copied (not shared) from a loaded SB3
    ``PPO`` model's ``policy.mlp_extractor.policy_net`` + ``policy.action_net``.
    """
    policy = model.policy
    mlp_extractor = policy.mlp_extractor

    pi_layers = [m for m in mlp_extractor.policy_net if isinstance(m, nn.Linear)]
    if not pi_layers:
        raise ValueError("SB3 policy_net has no Linear layers -- cannot build a frozen actor")
    hidden_layers = [layer.out_features for layer in pi_layers]
    observation_dim = int(pi_layers[0].in_features)
    action_dim = int(policy.action_net.out_features)

    activation_name = None
    for module in mlp_extractor.policy_net:
        if isinstance(module, nn.Module) and not isinstance(module, nn.Linear):
            for name, cls in _ACTIVATIONS.items():
                if isinstance(module, cls):
                    activation_name = name
                    break
        if activation_name is not None:
            break
    if activation_name is None:
        raise ValueError("could not detect an activation function in SB3 policy_net")

    action_low = float(policy.action_space.low.reshape(-1)[0])
    action_high = float(policy.action_space.high.reshape(-1)[0])

    actor = FrozenPPOActor(
        observation_dim=observation_dim,
        action_dim=action_dim,
        hidden_layers=hidden_layers,
        activation=activation_name,
        action_low=action_low,
        action_high=action_high,
    )
    actor.policy_net.load_state_dict(mlp_extractor.policy_net.state_dict())
    actor.action_net.load_state_dict(policy.action_net.state_dict())
    actor.eval()
    for parameter in actor.parameters():
        parameter.requires_grad_(False)
    return actor


def load_frozen_actor(model_dir) -> FrozenPPOActor:
    """Load a :class:`FrozenPPOActor` from ``<model_dir>/actor_architecture.json`` +
    ``<model_dir>/best_actor_state_dict.pt`` (or ``smoke_actor_state_dict.pt``). Only ``torch`` is
    required -- ``stable_baselines3`` is never imported by this loader.
    """
    import json
    from pathlib import Path

    model_dir = Path(model_dir)
    architecture_path = model_dir / "actor_architecture.json"
    if not architecture_path.is_file():
        raise FileNotFoundError(f"actor_architecture.json not found under {model_dir}")
    architecture = json.loads(architecture_path.read_text(encoding="utf-8"))

    state_dict_path = None
    for candidate in ("best_actor_state_dict.pt", "smoke_actor_state_dict.pt", "actor_state_dict.pt"):
        if (model_dir / candidate).is_file():
            state_dict_path = model_dir / candidate
            break
    if state_dict_path is None:
        raise FileNotFoundError(f"no actor state_dict file found under {model_dir}")

    actor = FrozenPPOActor(
        observation_dim=architecture["observation_dim"],
        action_dim=architecture["action_dim"],
        hidden_layers=architecture["hidden_layers"],
        activation=architecture["activation"],
        action_low=architecture.get("action_low", -1.0),
        action_high=architecture.get("action_high", 1.0),
    )
    state_dict = torch.load(state_dict_path, map_location="cpu", weights_only=True)
    actor.load_state_dict(state_dict)
    actor.eval()
    for parameter in actor.parameters():
        parameter.requires_grad_(False)
    return actor


def export_torchscript(actor: FrozenPPOActor, output_path) -> None:
    """Script (not trace) ``actor`` and save it -- a TorchScript module needs only PyTorch to
    run, never ``stable_baselines3``, and never calls ``.learn()`` / an optimizer / the critic.
    """
    actor.eval()
    scripted = torch.jit.script(actor)
    scripted.save(str(output_path))


#: The fixed source files that define the V6 algorithm's math/semantics (DLS solve, reward,
#: action mapping, observation, forward-only actor) -- hashed together into one fingerprint so an
#: inference bundle can detect "this algorithm code changed since export" (V6 prompt section 14).
_ALGORITHM_CODE_MANIFEST_FILES = (
    "srpdik/dls/solver.py",
    "srpdik/dls/locked_config.py",
    "srpdik/dls/standard_success.py",
    "srpdik/policy/mpdik_reward.py",
    "srpdik/policy/mpdik_action.py",
    "srpdik/features/mpdik_observation.py",
    "srpdik/mpdik_candidate_ranking.py",
    "kr810_mpdik/frozen_actor.py",
)


def compute_algorithm_code_manifest_sha256() -> str:
    """SHA-256 over the sorted ``sha256(relpath)  relpath`` lines of every file in
    :data:`_ALGORITHM_CODE_MANIFEST_FILES` -- a single fingerprint of the algorithm code an
    inference bundle depends on, independent of the checkpoint weights themselves.
    """
    import hashlib

    from srpdik.paths import project_root
    from srpdik.utils.checksum import sha256_file

    root = project_root()
    lines = []
    for relpath in _ALGORITHM_CODE_MANIFEST_FILES:
        path = root / relpath
        if not path.is_file():
            raise FileNotFoundError(f"algorithm code manifest file not found: {path}")
        lines.append(f"{sha256_file(path)}  {relpath}")
    manifest_text = "\n".join(sorted(lines)) + "\n"
    return hashlib.sha256(manifest_text.encode("utf-8")).hexdigest()

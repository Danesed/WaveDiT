"""Typed experiment configuration loaded from a single YAML file.

A whole training run is described by one readable YAML file (see ``configs/``).
The launcher scripts parse it into the nested :class:`Config` dataclass below, so
the rest of the codebase works with attribute access (``cfg.train.lr``) instead of
a wall of argparse flags. Configs round-trip to plain dicts so they can be embedded
in checkpoints, making every checkpoint self-contained for generation.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

from .utils import get_logger

logger = get_logger(__name__)

FLOW_FORMULATIONS = ("rectified", "cfm", "ot_fm")
PRECISIONS = ("fp32", "fp16", "bf16")
SAMPLERS = ("multistep", "heun", "euler")


@dataclass
class DataConfig:
    """Where the data lives and how conditions are interpreted."""

    metadata_csv: str | None = None        # CSV mode (recommended); takes priority
    data_folder: str | None = None         # filename-parsing mode (fallback)
    conditions: dict[str, str] = field(default_factory=lambda: {"age": "numeric"})
    image_size: tuple[int, int, int] = (224, 224, 224)
    val_split: float = 0.2
    num_workers: int = 8
    # CSV-only options
    filepath_col: str = "FilePath"
    subject_id_col: str = "SubjectID"
    filter_col: str | None = "Condition"
    filter_value: str | None = "CN"
    # filename-mode option
    require_conditions_in_filename: bool = True

    def __post_init__(self):
        self.image_size = tuple(int(v) for v in self.image_size)
        if len(self.image_size) != 3:
            raise ValueError(f"data.image_size must have 3 values, got {self.image_size}")
        self.conditions = {str(k).lower(): str(v).lower() for k, v in self.conditions.items()}
        for name, kind in self.conditions.items():
            if kind not in ("numeric", "categorical"):
                raise ValueError(f"condition '{name}' has invalid type '{kind}' (numeric|categorical)")


@dataclass
class ModelConfig:
    """HDiT backbone geometry and the flow-matching objective."""

    patch_size: tuple[int, int] = (8, 8)
    cond_embed_dim: int = 256
    slice_embed_dim: int = 256
    flow: str = "cfm"
    morpheus_scale: float = 1.0
    # Token representation. DEV-FORK DEFAULT: TokenRep ON ('overlap_conv' patch_embed +
    # 'pixel_shuffle' patch_decode), which add zero-init residual structure to the token
    # embed/decode. Both are warm-start safe and free at train time: a linear (paper-
    # baseline) checkpoint still loads with an identical forward output (the residual
    # branches are zero-gated; loading just reports 4 benign 'missing' keys). Set both
    # back to 'linear' for the exact paper baseline.
    patch_embed: str = "overlap_conv"       # linear | overlap_conv  (TokenRep, dev default)
    patch_decode: str = "pixel_shuffle"     # linear | pixel_shuffle (TokenRep, dev default)
    patch_embed_band_mult: int = 8          # overlap_conv hidden width = in_channels * this
    # DeCo high-frequency decode branch (arXiv:2511.19365): a per-sub-voxel coordinate-MLP
    # decoder that reads the full-resolution noised input and is AdaLN-conditioned on the
    # coarse token, adding an HF velocity residual. Zero-init -> bit-identical when off.
    hf_decode: str = "none"                 # none | deco
    hf_model_channels: int = 64             # per-sub-voxel MLP width of the HF branch
    hf_num_blocks: int = 3                  # residual MLP blocks in the HF branch
    hf_max_freqs: int = 8                   # DCT coordinate-code frequencies (max_freqs^2 features)
    # JiT x-prediction (arXiv:2511.13720): with 'x' the backbone predicts the clean wavelet
    # latent x1_hat and the velocity is derived as v = (x1_hat - x_t) / max(1 - t, x_pred_t_eps),
    # in training and in sampling. Needs flow='cfm' (x_t = t x1 + (1 - t) x0, t = 1 clean,
    # the same convention as JiT). Default 'v' is the original velocity prediction, bit-exact.
    prediction: str = "v"                   # v | x
    x_pred_t_eps: float = 0.05              # clamp on 1 - t for the x -> v conversion
    levels: list[dict] = field(default_factory=list)
    mapping: dict = field(default_factory=dict)

    def __post_init__(self):
        self.patch_size = tuple(int(v) for v in self.patch_size)
        if len(self.patch_size) != 2:
            raise ValueError(f"model.patch_size must have 2 values, got {self.patch_size}")
        if self.flow not in FLOW_FORMULATIONS:
            raise ValueError(f"model.flow must be one of {FLOW_FORMULATIONS}, got '{self.flow}'")
        if self.patch_embed not in ("linear", "overlap_conv"):
            raise ValueError(f"model.patch_embed must be 'linear' or 'overlap_conv', got '{self.patch_embed}'")
        if self.patch_decode not in ("linear", "pixel_shuffle"):
            raise ValueError(f"model.patch_decode must be 'linear' or 'pixel_shuffle', got '{self.patch_decode}'")
        if self.patch_decode == "pixel_shuffle" and self.patch_size[0] != self.patch_size[1]:
            raise ValueError(f"patch_decode='pixel_shuffle' needs a square patch, got {self.patch_size}")
        if int(self.patch_embed_band_mult) < 1:
            raise ValueError(f"model.patch_embed_band_mult must be >= 1, got {self.patch_embed_band_mult}")
        self.patch_embed_band_mult = int(self.patch_embed_band_mult)
        if self.hf_decode not in ("none", "deco"):
            raise ValueError(f"model.hf_decode must be 'none' or 'deco', got '{self.hf_decode}'")
        self.hf_model_channels = int(self.hf_model_channels)
        self.hf_num_blocks = int(self.hf_num_blocks)
        self.hf_max_freqs = int(self.hf_max_freqs)
        if self.hf_decode == "deco" and min(self.hf_model_channels, self.hf_num_blocks, self.hf_max_freqs) < 1:
            raise ValueError("model.hf_* params must be >= 1 when hf_decode='deco'")
        if self.prediction not in ("v", "x"):
            raise ValueError(f"model.prediction must be 'v' or 'x', got '{self.prediction}'")
        if self.prediction == "x" and self.flow != "cfm":
            raise ValueError(f"model.prediction='x' needs model.flow='cfm', got '{self.flow}'")
        self.x_pred_t_eps = float(self.x_pred_t_eps)
        if not 0.0 < self.x_pred_t_eps < 1.0:
            raise ValueError(f"model.x_pred_t_eps must be in (0, 1), got {self.x_pred_t_eps}")


@dataclass
class TrainConfig:
    epochs: int = 200
    batch_size: int = 8
    lr: float = 1e-4
    weight_decay: float = 1e-5
    grad_clip_norm: float = 1.0
    early_stop_patience: int = 200
    num_flow_steps_sampling: int = 10
    resume_from: str | None = None


@dataclass
class SamplingConfig:
    sampler: str = "multistep"  # DPM-Solver++ 2M, 13 evaluations; heun and euler use train.num_flow_steps_sampling
    cfg_rescale: float = 0.7

    def __post_init__(self):
        if self.sampler not in SAMPLERS:
            raise ValueError(f"sampling.sampler must be one of {SAMPLERS}, got '{self.sampler}'")


@dataclass
class LoggingConfig:
    wandb: bool = False
    wandb_project: str = "WaveDiT"
    wandb_entity: str | None = None
    checkpoint_dir: str = "./checkpoints"


@dataclass
class PostTrainGenConfig:
    """Optional sample generation immediately after training finishes."""

    enabled: bool = False
    num_samples: int = 2
    conditions: list[str] = field(default_factory=lambda: ["age=35.0", "age=75.0"])
    save_size: tuple[int, int, int] = (182, 218, 182)
    cfg_scale: float = 1.0

    def __post_init__(self):
        self.save_size = tuple(int(v) for v in self.save_size)


@dataclass
class Config:
    run_name: str = "wavedit_run"
    seed: int = 42
    device: str = "cuda"
    precision: str = "bf16"
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    post_train_generation: PostTrainGenConfig = field(default_factory=PostTrainGenConfig)

    def __post_init__(self):
        if self.precision not in PRECISIONS:
            raise ValueError(f"precision must be one of {PRECISIONS}, got '{self.precision}'")

    # ------------------------------------------------------------------ #
    # Serialisation
    # ------------------------------------------------------------------ #
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Config":
        section_types = {
            "data": DataConfig,
            "model": ModelConfig,
            "train": TrainConfig,
            "sampling": SamplingConfig,
            "logging": LoggingConfig,
            "post_train_generation": PostTrainGenConfig,
        }
        kwargs: dict[str, Any] = {}
        for key, value in data.items():
            if key in section_types:
                kwargs[key] = _build_section(section_types[key], value)
            elif key in {f.name for f in fields(cls)}:
                kwargs[key] = value
            else:
                logger.warning("Ignoring unknown top-level config key: '%s'", key)
        return cls(**kwargs)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Config":
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")
        with path.open("r") as f:
            data = yaml.safe_load(f) or {}
        logger.info("Loaded configuration from %s", path)
        return cls.from_dict(data)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def _build_section(section_cls, value: dict[str, Any] | None):
    if value is None:
        return section_cls()
    if not isinstance(value, dict):
        raise TypeError(f"Expected a mapping for section '{section_cls.__name__}', got {type(value)}")
    known = {f.name for f in fields(section_cls)}
    kwargs = {}
    for key, val in value.items():
        if key in known:
            kwargs[key] = val
        else:
            logger.warning("Ignoring unknown key '%s' in section '%s'", key, section_cls.__name__)
    return section_cls(**kwargs)

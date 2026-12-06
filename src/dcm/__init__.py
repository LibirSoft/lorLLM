"""Dynamic Context Matrix (DCM) research package.

Submodules requiring PyTorch are imported lazily so pure-Python utilities
(such as configuration parsing and synthetic dataset generation) can be used
and tested without requiring a GPU or PyTorch installation.
"""

from dcm.config import (
    DataConfig,
    ExperimentConfig,
    LoRAConfig,
    ModelConfig,
    Phase0Config,
    TrainConfig,
    WriterConfig,
    load_config,
    save_config,
)

__all__ = [
    "DataConfig",
    "ExperimentConfig",
    "LoRAConfig",
    "ModelConfig",
    "Phase0Config",
    "TrainConfig",
    "WriterConfig",
    "load_config",
    "save_config",
    "DCMModel",
    "DynamicLayerState",
    "DynamicLoRALinear",
    "DynamicLoRAManager",
    "DynamicMemoryState",
    "DirectKVMemoryWriter",
    "PerceiverMemoryWriter",
    "TargetModuleSpec",
    "inject_dynamic_lora",
]


def __getattr__(name: str):
    if name in {
        "DynamicLayerState",
        "DynamicLoRALinear",
        "DynamicLoRAManager",
        "DynamicMemoryState",
        "TargetModuleSpec",
        "inject_dynamic_lora",
    }:
        from dcm import dynamic_lora

        return getattr(dynamic_lora, name)
    if name in {"DirectKVMemoryWriter", "PerceiverMemoryWriter"}:
        from dcm import memory_writer

        return getattr(memory_writer, name)
    if name == "DCMModel":
        from dcm.model import DCMModel

        return DCMModel
    raise AttributeError(f"module 'dcm' has no attribute {name!r}")

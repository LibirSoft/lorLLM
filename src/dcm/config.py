"""Typed experiment configuration dataclasses and YAML serialization."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional


@dataclass
class ModelConfig:
    model_name: str = "Qwen/Qwen3-0.6B"
    dtype: str = "bfloat16"
    enable_thinking: bool = False


@dataclass
class LoRAConfig:
    target_modules: list[str] = field(default_factory=lambda: ["mlp.down_proj"])
    layer_indices: Optional[list[int]] = None
    static_rank: int = 32
    static_alpha: float = 32.0
    dynamic_rank: int = 16
    dynamic_alpha: float = 16.0
    dynamic_mode: str = "fixed_a"  # "fixed_a" or "dynamic_ab"
    dynamic_rank_by_module: Optional[dict[str, int]] = None


@dataclass
class WriterConfig:
    writer_type: str = "perceiver"  # "perceiver" or "direct_kv"
    writer_dim: int = 512
    num_heads: int = 8
    num_layers: int = 2
    dropout: float = 0.0
    init_scale: float = 0.02
    a_init_scale: float = 0.02
    b_init_scale: float = 0.005
    pos_prior_init_scale: float = 8.0
    val_skip_init: float = 0.02
    val_prop_init: float = 0.02
    val_mixer_layers: int = 0
    bidir_chunk_layers: int = 0
    whitened_keys: bool = False
    key_ridge_init: float = 0.1
    use_input_layernorm: bool = False
    key_scale_init: float = 2.0
    use_last_layer_hs: bool = True
    gate_init_bias: float = 2.0
    max_memory_norm: Optional[float] = None
    recurrence_mode: str = "legacy"  # "legacy" or "slot_bank"
    num_write_queries: Optional[int] = None
    per_layer_film: bool = False
    salience_threshold: float = 0.15
    erase_theta_init: float = 0.72
    erase_tau_init: float = 10.0
    eviction_age_penalty: float = 0.005
    sparsity_weight: float = 0.0
    capacity_dropout_choices: Optional[list[int]] = None
    erase_key_dim: int = 0
    use_intra_dedup: bool = True
    folded_key_metric_rank: int = 0
    decoupled_key_router: bool = False
    erase_key_value_free: bool = False
    write_budget_target: Optional[float] = None
    write_budget_weight: float = 0.0
    attn_repel_weight: float = 0.0
    chunk_write_topk: Optional[int] = None
    learnable_router_temp: bool = False
    router_temp_init: float = 1.0
    attn_repel_normalized: bool = False
    key_orth_weight: float = 0.0
    key_orth_margin: float = 0.25
    key_attn_entropy_weight: float = 0.0
    gate_bimodal_weight: float = 0.0
    key_metric_gain_init_std: float = 0.0
    key_ridge_floor: float = 0.02
    write_budget_pre_topk: bool = False
    distractor_gate_weight: float = 0.0
    erase_deadzone_margin: float = 0.0
    erase_use_projected_keys: bool = False
    erase_collateral_weight: float = 0.0
    val_span_conv_kernel: int = 0
    gate_leaky_slope: float = 0.0
    min_write_target: Optional[float] = None
    min_write_weight: float = 0.0
    attn_diversity_weight: float = 0.02
    direct_key_scale_init: float = 1.0
    state_gate_bias_init: float = -0.5
    retain_gate_bias_init: float = 1.0
    use_target_outputs: bool = False
    val_base_skip_init: float = 0.25
    selection_temp_start: float = 0.30
    selection_temp_end: float = 0.08
    diversity_beta_v: float = 0.10
    diversity_beta_up: float = 0.05
    selection_noise_std: float = 0.02
    selection_noise_steps: int = 300
    update_v_theta_init: float = 0.85
    update_v_tau_init: float = 8.0
    importance_hidden_dim: int = 128
    # Stage 2B: EMA key centering, low-rank folded metric, calibrated conflict, atomic replace
    kv_use_ema_centering: bool = False
    kv_ema_decay: float = 0.995
    kv_center_gamma_max: float = 0.75
    kv_center_gamma_ramp_steps: int = 400
    kv_metric_rank: int = 0
    kv_conflict_ema_centering: bool = False
    kv_atomic_replace: bool = False
    kv_atomic_k_rep_v: int = 4
    kv_atomic_k_rep_up: int = 2
    kv_atomic_temp_start: float = 0.20
    kv_atomic_temp_end: float = 0.05
    kv_atomic_match_threshold: float = 0.50
    # Stage 3A: goal-conditioned SKIP/FREE/PIN write gate, V+Up pin partition, bounded tau
    stage3a_write_gate: bool = False
    stage3a_pin_quota_v: int = 16
    stage3a_pin_quota_up: int = 4
    kv_tau_max: float = 0.0  # 0.0 = legacy unbounded (B5); >0 (e.g. 20.0) clamps erase/update tau
    kv_replace_logit_bce: bool = False  # True = FP32 logit-space BCE with exact src_id tracking


@dataclass
class DataConfig:
    train_samples: int = 4000
    val_samples: int = 200
    test_samples: int = 300
    facts_per_chunk: int = 5
    questions_per_chunk: int = 1
    num_facts: int = 5
    distractor_sentences: int = 6
    difficulty: str = "full"  # "easy" or "full"
    streaming_train: bool = False
    max_chunk_tokens: int = 512
    max_query_tokens: int = 192
    max_teacher_tokens: int = 704
    min_chunks: int = 2
    max_chunks: int = 6
    eval_chunks: list[int] = field(default_factory=lambda: [4, 8])
    real_text_ratio: float = 0.0
    max_episode_teacher_tokens: int = 2048
    benchmark_version: str = "v2"
    train_extra_mid_qa: bool = False
    train_extra_hop_qa: bool = False
    train_city_attr_prob: Optional[float] = None
    squad_ratio: float = 0.0
    hotpot_ratio: float = 0.0
    dialogue_ratio: float = 0.0
    synthetic_ratio: float = 1.0
    raw_query_ratio: float = 0.0
    max_chunk_words: int = 160
    val_squad_samples: int = 24
    val_hotpot_samples: int = 24
    val_dialogue_samples: int = 24
    squad_max_qas_per_para: int = 2
    hotpot_items_per_episode: int = 1
    val_squad_n1_samples: int = 0
    cf_swap_prob: float = 0.5
    probes_per_para: int = 6
    val_cf_samples: int = 32
    seed: int = 42


@dataclass
class TrainConfig:
    output_dir: str = "runs/phase1"
    init_from: Optional[str] = None
    batch_size: int = 8
    grad_accum_steps: int = 2
    lr: float = 3e-4
    writer_lr: Optional[float] = None
    weight_decay: float = 0.01
    warmup_steps: int = 100
    max_steps: int = 1000
    eval_every: int = 100
    log_every: int = 20
    grad_clip: float = 1.0
    lambda_kd: float = 1.0
    lambda_lm: float = 1.0
    kd_temperature: float = 1.0
    kd_top_k: Optional[int] = 256
    intermediate_eval_chunk: Optional[int] = 2
    student_grad_checkpointing: bool = False
    reset_gates_on_warmstart: bool = False
    override_gate_bias_on_warmstart: bool = False
    confidence_gated_kd: bool = False
    random_intermediate_chunk: bool = False
    max_new_tokens: int = 32
    seed: int = 42
    gate_bias_shift_on_warmstart: float = 0.0
    override_erase_params_on_warmstart: bool = False
    tail_token_weight: float = 1.0
    eos_token_weight: float = 1.0
    val_n8_samples: int = 0
    kd_gold_prob_threshold: Optional[float] = None
    early_span_weighting: bool = False
    stage1_steps: int = 0
    lambda_neg_kl: float = 0.0
    neg_query_count: int = 2
    lr_pretrained_writer: Optional[float] = None
    lr_new_heads: Optional[float] = None
    freeze_pretrained_steps: int = 0
    lambda_match: float = 0.0
    lambda_neighbor: float = 0.0
    bptt_k: int = 0
    neg_kl_full_vocab: bool = True
    # Stage 2B training options (all default off for B0 backwards compatibility)
    stage2b_mode: bool = False
    lr_importance_head: Optional[float] = None
    lr_conflict_head: Optional[float] = None
    lr_new_s2b_heads: Optional[float] = None
    weight_update_new: float = 2.0
    weight_same_entity_unchanged: float = 1.5
    weight_other_entity_unchanged: float = 1.25
    weight_noop: float = 1.25
    weight_cf: float = 1.25
    lambda_stale_margin: float = 0.0
    stale_margin: float = 0.50
    lambda_fp_erase: float = 0.0
    fp_neg_margin: float = 0.55
    lambda_replace: float = 0.0
    lambda_noop: float = 0.0
    lambda_orth_v: float = 0.0
    lambda_orth_up: float = 0.0
    orth_margin_v: float = 0.35
    orth_margin_up: float = 0.40
    lambda_center: float = 0.0
    lambda_thin: float = 0.0
    calibrate_ema_chunks: int = 0
    strict_bf16_eval: bool = False
    bf16_roundtrip_train_after_step: int = 0
    # Stage 3A training options (all default off for Stage 2B backwards compatibility)
    lambda_write_gate: float = 0.0
    grad_clip_pretrained: Optional[float] = None
    grad_clip_importance: Optional[float] = None
    grad_clip_conflict: Optional[float] = None
    grad_clip_new_s2b: Optional[float] = None


@dataclass
class Phase0Config:
    steps: int = 100
    lr: float = 0.05
    weight_decay: float = 0.0
    max_new_tokens: int = 32


@dataclass
class ExperimentConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    lora: LoRAConfig = field(default_factory=LoRAConfig)
    writer: WriterConfig = field(default_factory=WriterConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    phase0: Phase0Config = field(default_factory=Phase0Config)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _merge_dataclass(cls: type, raw: Optional[dict[str, Any]]):
    if not raw:
        return cls()
    valid_fields = {f_name for f_name in cls.__dataclass_fields__}
    filtered = {k: v for k, v in raw.items() if k in valid_fields}
    return cls(**filtered)


def config_from_dict(raw: dict[str, Any]) -> ExperimentConfig:
    """Build an ExperimentConfig from a raw dictionary."""
    return ExperimentConfig(
        model=_merge_dataclass(ModelConfig, raw.get("model")),
        lora=_merge_dataclass(LoRAConfig, raw.get("lora")),
        writer=_merge_dataclass(WriterConfig, raw.get("writer")),
        data=_merge_dataclass(DataConfig, raw.get("data")),
        train=_merge_dataclass(TrainConfig, raw.get("train")),
        phase0=_merge_dataclass(Phase0Config, raw.get("phase0")),
    )


def load_config(path: str | Path) -> ExperimentConfig:
    """Load an ExperimentConfig from a YAML file."""
    import yaml

    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return config_from_dict(raw)


def save_config(cfg: ExperimentConfig, path: str | Path) -> None:
    """Save an ExperimentConfig to a YAML file."""
    import yaml

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        yaml.safe_dump(cfg.to_dict(), sort_keys=False), encoding="utf-8"
    )

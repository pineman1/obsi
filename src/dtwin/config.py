"""config.yaml 로드 및 검증."""
from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, field_validator


class ConfigError(Exception):
    """설정 파일 문제 (사용자에게 그대로 보여줄 메시지)."""


class Config(BaseModel):
    model_config = ConfigDict(extra="ignore")

    vault_path: Path
    exclude_folders: list[str] = ["22", "41", "42"]
    ollama_host: str = "http://localhost:11434"
    embed_model: str = "bge-m3"
    llm_model: str = "qwen2.5:7b"
    index_dir: Path = Path("data/index")
    # 2단계: 청킹 / 임베딩
    chunk_max_chars: int = 1200
    chunk_min_chars: int = 150
    chunk_overlap: int = 150
    embed_batch_size: int = 16
    # 3단계: 검색 / 생성
    search_top_k: int = 6
    search_max_per_note: int = 2
    search_min_score: float = 0.0
    use_centering: bool = False
    llm_temperature: float = 0.2
    llm_timeout: float = 300.0
    llm_num_ctx: int = 8192
    # 5단계: 2단계 깔때기
    cache_dir: Path = Path("data/cache")
    sieve_candidates: int = 50
    sieve_context_chars: int = 1500
    sieve_retries: int = 2
    sieve_temperature: float = 0.0
    sieve_seed: int = 0
    # 6단계: 항해 (Version 2)
    nav_max_steps: int = 5
    nav_w_dir: float = 1.0
    nav_w_prog: float = 1.0
    nav_w_sieve: float = 0.5
    nav_lambda0: float = 0.5
    nav_lambda_mode: str = "linear"
    nav_lambda_decay: float = 0.7
    nav_domain_level: str = "slot"
    nav_step_fraction: float = 1.0
    nav_sample_temperature: float = 0.0
    nav_seed: int = 0
    nav_arrive_angle_deg: float = 15.0
    nav_patience: int = 2
    nav_min_move_deg: float = 3.0
    nav_revisit_bonus: float = 0.5
    # 7단계: 항해 (Version 1, 대항해 시대 — 목적지 없이 질문만)
    nav1_explore_ratio: float = 0.5
    nav1_w_rel: float = 1.0
    nav1_w_div: float = 1.0
    nav1_w_dom: float = 0.5
    nav1_w_sieve: float = 0.5
    nav1_max_angle_deg: float = 78.0
    nav1_goal_mix: float = 0.5
    # 8단계: 출력 생성기 (나침반 기여도 + 핵심 키)
    key_context_chars: int = 1000
    key_max_checked: int = 8
    key_max_regens: int = 1
    key_strict: bool = False
    report_dir: Path = Path("data/reports")

    @field_validator("key_context_chars", "key_max_checked")
    @classmethod
    def _positive_int(cls, v: int) -> int:
        if v <= 0:
            raise ValueError("key_context_chars/key_max_checked는 1 이상이어야 합니다.")
        return v

    @field_validator("key_max_regens")
    @classmethod
    def _non_negative_int(cls, v: int) -> int:
        if v < 0:
            raise ValueError("key_max_regens는 0 이상이어야 합니다.")
        return v

    @field_validator("exclude_folders", mode="before")
    @classmethod
    def _normalize_folders(cls, v):
        # YAML에서 22 (정수)로 써도 "22"로, 5 -> "05"로 통일
        return [str(x).strip().zfill(2) for x in (v or [])]

    @field_validator("vault_path")
    @classmethod
    def _vault_exists(cls, v: Path) -> Path:
        v = Path(v).expanduser()
        if not v.exists():
            raise ValueError(f"볼트 경로가 존재하지 않습니다: {v}")
        if not v.is_dir():
            raise ValueError(f"볼트 경로가 폴더가 아닙니다: {v}")
        return v


def load_config(path: str | Path = "config.yaml") -> Config:
    p = Path(path)
    if not p.exists():
        raise ConfigError(f"설정 파일을 찾을 수 없습니다: {p.resolve()}")
    try:
        data = yaml.safe_load(p.read_text(encoding="utf-8-sig")) or {}
    except yaml.YAMLError as e:
        raise ConfigError(f"config.yaml 문법 오류: {e}") from e
    if not isinstance(data, dict):
        raise ConfigError("config.yaml 최상위는 key: value 형태여야 합니다.")
    try:
        return Config(**data)
    except Exception as e:  # pydantic ValidationError 포함
        raise ConfigError(f"config.yaml 검증 실패:\n{e}") from e

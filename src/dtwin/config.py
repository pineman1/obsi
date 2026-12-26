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
    # LLM 호출 공용 설정 (옛 5단계 sieve에서 쓰던 이름을 그대로 재사용: 재시도/temperature/seed)
    cache_dir: Path = Path("data/cache")
    sieve_retries: int = 2
    sieve_temperature: float = 0.0
    sieve_seed: int = 0
    report_dir: Path = Path("data/reports")
    # 재작성 2/5: 노트 키워드 추출
    keywords_context_chars: int = 3000
    keywords_min: int = 3
    keywords_max: int = 8
    keywords_max_links: int = 3
    # 재작성 3/5: 키워드 연상 분기 탐색 (walk)
    walk_n0: int = 2
    walk_r: int = 3
    walk_depth: int = 4
    walk_start_pool: int = 10
    walk_candidates: int = 5
    walk_judge_weight: float = 0.6
    walk_link_bonus: float = 0.15
    walk_weights_early: list[float] = [0.7, 0.3, 0.0]
    walk_weights_mid: list[float] = [0.45, 0.45, 0.10]
    walk_weights_late: list[float] = [0.10, 0.30, 0.60]
    walk_merge_duplicate_leaves: bool = False
    walk_max_leaves: int = 300
    walk_seed: int = 0
    # 재작성 4/5: 문장 생성·다리 확인·계층 정렬
    compose_sentence_max_chars: int = 140
    compose_bridge_min_cos: float = 0.35
    compose_workers: int = 1
    compose_order_retries: int = 2

    @field_validator("compose_sentence_max_chars", "compose_workers")
    @classmethod
    def _compose_positive_int(cls, v: int) -> int:
        if v <= 0:
            raise ValueError("compose_sentence_max_chars/compose_workers는 1 이상이어야 합니다.")
        return v

    @field_validator("compose_order_retries")
    @classmethod
    def _compose_non_negative_int(cls, v: int) -> int:
        if v < 0:
            raise ValueError("compose_order_retries는 0 이상이어야 합니다.")
        return v

    @field_validator("compose_bridge_min_cos")
    @classmethod
    def _compose_bridge_min_cos_range(cls, v: float) -> float:
        if not -1.0 <= v <= 1.0:
            raise ValueError("compose_bridge_min_cos는 -1~1 범위여야 합니다.")
        return v

    @field_validator("walk_n0", "walk_r", "walk_depth", "walk_start_pool", "walk_candidates", "walk_max_leaves")
    @classmethod
    def _walk_positive_int(cls, v: int) -> int:
        if v <= 0:
            raise ValueError("walk_n0/walk_r/walk_depth/walk_start_pool/walk_candidates/walk_max_leaves는 1 이상이어야 합니다.")
        return v

    @field_validator("walk_judge_weight")
    @classmethod
    def _walk_judge_weight_range(cls, v: float) -> float:
        if not 0.0 <= v <= 1.0:
            raise ValueError("walk_judge_weight는 0~1 범위여야 합니다.")
        return v

    @field_validator("walk_link_bonus")
    @classmethod
    def _walk_link_bonus_range(cls, v: float) -> float:
        if v < 0.0:
            raise ValueError("walk_link_bonus는 0 이상이어야 합니다.")
        return v

    @field_validator("walk_weights_early", "walk_weights_mid", "walk_weights_late")
    @classmethod
    def _walk_weights_anchor(cls, v: list[float]) -> list[float]:
        if len(v) != 3:
            raise ValueError("walk_weights_* 는 [입력, 노트키워드, 아웃풋] 길이 3의 리스트여야 합니다.")
        if any(x < 0 for x in v):
            raise ValueError("walk_weights_* 의 값은 0 이상이어야 합니다.")
        if sum(v) <= 0:
            raise ValueError("walk_weights_* 의 합은 0보다 커야 합니다.")
        return v

    @field_validator("keywords_context_chars", "keywords_min", "keywords_max")
    @classmethod
    def _positive_int(cls, v: int) -> int:
        if v <= 0:
            raise ValueError("keywords_context_chars/keywords_min/keywords_max는 1 이상이어야 합니다.")
        return v

    @field_validator("keywords_max_links")
    @classmethod
    def _non_negative_links(cls, v: int) -> int:
        if v < 0:
            raise ValueError("keywords_max_links는 0 이상이어야 합니다.")
        return v

    @field_validator("keywords_max")
    @classmethod
    def _max_ge_min(cls, v: int, info) -> int:
        min_v = info.data.get("keywords_min")
        if min_v is not None and v < min_v:
            raise ValueError("keywords_max는 keywords_min 이상이어야 합니다.")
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

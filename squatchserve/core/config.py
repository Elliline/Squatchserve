"""Configuration management for SquatchServe"""
import os
from pathlib import Path
from typing import Optional
import yaml


class ModelConfig:
    def __init__(self, model_id: str, data: dict):
        self.id = model_id
        self.path = data.get("path")
        self.base_model = data.get("base_model")
        self.type = data.get("type", "local")  # local, huggingface, lora
        self.default_system_prompt = data.get("default_system_prompt", "")
        self.quantization = data.get("quantization")  # None, "4bit", "8bit"


class Config:
    def __init__(self, config_path: Optional[str] = None):
        self.config_path = config_path or os.environ.get(
            "SQUATCHSERVE_CONFIG",
            str(Path(__file__).parent.parent.parent / "config.yaml")
        )
        self._data = {}
        self.models: dict[str, ModelConfig] = {}
        self.load()

    def load(self):
        """Load configuration from YAML file"""
        config_file = Path(self.config_path)
        if config_file.exists():
            with open(config_file) as f:
                self._data = yaml.safe_load(f) or {}
        else:
            self._data = {}

        # Parse model configs
        for model_id, model_data in self._data.get("models", {}).items():
            self.models[model_id] = ModelConfig(model_id, model_data)

    @property
    def host(self) -> str:
        return self._data.get("server", {}).get("host", "0.0.0.0")

    @property
    def port(self) -> int:
        return self._data.get("server", {}).get("port", 8000)

    @property
    def default_temperature(self) -> float:
        return self._data.get("defaults", {}).get("temperature", 0.7)

    @property
    def default_max_tokens(self) -> int:
        return self._data.get("defaults", {}).get("max_tokens", 512)

    @property
    def default_top_p(self) -> float:
        return self._data.get("defaults", {}).get("top_p", 0.9)

    @property
    def idle_timeout(self) -> int:
        """Seconds before idle models are unloaded (default 300 = 5 min)"""
        return int(self._data.get("defaults", {}).get("idle_timeout", 300))


# Global config instance
_config: Optional[Config] = None


def get_config() -> Config:
    global _config
    if _config is None:
        _config = Config()
    return _config

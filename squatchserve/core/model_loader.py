"""Model loading for SquatchServe - loads HuggingFace/safetensors models directly"""
import gc
import threading
import time
import torch
from typing import Optional
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

from .config import ModelConfig, get_config
from ..utils.gpu import get_device, clear_gpu_memory, get_gpu_info
from ..utils.logging import get_logger

logger = get_logger("squatchserve.model_loader")


class LoadedModel:
    """Represents a loaded model with its tokenizer"""
    def __init__(self, model_id: str, model, tokenizer, config: ModelConfig):
        self.id = model_id
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.last_used_at = time.time()

    def touch(self):
        """Update last used timestamp"""
        self.last_used_at = time.time()

    def unload(self) -> dict:
        """Unload the model from memory and free GPU resources"""
        # Get memory before unloading
        gpu_info_before = get_gpu_info()
        memory_before = sum(
            d["memory_allocated"] for d in gpu_info_before.get("devices", [])
        )

        # For PEFT models, get the base model reference
        base_model = None
        if hasattr(self.model, 'base_model'):
            base_model = self.model.base_model
        if hasattr(self.model, 'model'):
            base_model = self.model.model

        # Delete all parameter tensors explicitly
        def clear_model_tensors(model):
            if model is None:
                return
            # Clear all parameters
            for param in model.parameters():
                param.data = torch.empty(0)
                if param.grad is not None:
                    param.grad = None
            # Clear all buffers
            for buf in model.buffers():
                buf.data = torch.empty(0)
            # Clear modules recursively
            if hasattr(model, '_modules'):
                for module in model._modules.values():
                    if module is not None:
                        clear_model_tensors(module)
                model._modules.clear()

        # Clear the PEFT wrapper and base model
        clear_model_tensors(self.model)
        if base_model is not None:
            clear_model_tensors(base_model)
            del base_model

        # Delete all references
        del self.model
        del self.tokenizer
        self.model = None
        self.tokenizer = None

        # Multiple rounds of cleanup
        for _ in range(3):
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()

        # Get memory after unloading
        gpu_info_after = get_gpu_info()
        memory_after = sum(
            d["memory_allocated"] for d in gpu_info_after.get("devices", [])
        )

        memory_freed = memory_before - memory_after
        return {
            "memory_freed_bytes": memory_freed,
            "memory_freed_gb": round(memory_freed / (1024**3), 2)
        }


class ModelManager:
    """Manages loading and unloading of models.

    Thread-safe: uses RLock for all operations on loaded_models.
    """

    def __init__(self):
        self.loaded_models: dict[str, LoadedModel] = {}
        self.config = get_config()
        self._lock = threading.RLock()  # Reentrant lock for thread safety
        self._loading: set[str] = set()  # Models currently being loaded

    def get_available_models(self) -> list[dict]:
        """Get list of all available models from config"""
        models = []
        with self._lock:
            for model_id, model_config in self.config.models.items():
                models.append({
                    "id": model_id,
                    "path": model_config.path,
                    "type": model_config.type,
                    "loaded": model_id in self.loaded_models
                })
        return models

    def is_loaded(self, model_id: str) -> bool:
        """Check if a model is loaded"""
        with self._lock:
            return model_id in self.loaded_models

    def get_model(self, model_id: str, touch: bool = True) -> Optional[LoadedModel]:
        """Get a loaded model by ID. Updates last_used_at timestamp by default."""
        with self._lock:
            model = self.loaded_models.get(model_id)
            if model and touch:
                model.touch()
            return model

    def load_model(
        self,
        model_id: str,
        device: Optional[str] = None,
        quantization: Optional[str] = None
    ) -> LoadedModel:
        """Load a model into memory. Thread-safe."""
        # Quick check with lock - return if already loaded
        with self._lock:
            if model_id in self.loaded_models:
                return self.loaded_models[model_id]

            # Check if another thread is loading this model
            if model_id in self._loading:
                logger.info(f"Model '{model_id}' is being loaded by another request, waiting...")

        # Wait for other thread to finish loading (poll with short sleep)
        while True:
            with self._lock:
                if model_id in self.loaded_models:
                    return self.loaded_models[model_id]
                if model_id not in self._loading:
                    # Not loaded and not being loaded - we should load it
                    self._loading.add(model_id)
                    break
            time.sleep(0.1)

        # Now we're responsible for loading this model
        try:
            if model_id not in self.config.models:
                raise ValueError(f"Unknown model: {model_id}")

            model_config = self.config.models[model_id]
            device = get_device(device)

            # Use model config's quantization as default if not explicitly specified
            if quantization is None:
                quantization = model_config.quantization

            # Configure quantization
            quantization_config = None
            if quantization == "4bit":
                quantization_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.bfloat16,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4"
                )
            elif quantization == "8bit":
                quantization_config = BitsAndBytesConfig(load_in_8bit=True)

            # Load based on model type (this is the slow part, done outside lock)
            if model_config.type == "lora":
                model, tokenizer = self._load_lora_model(
                    model_config, device, quantization_config
                )
            else:
                model, tokenizer = self._load_standard_model(
                    model_config, device, quantization_config
                )

            loaded = LoadedModel(model_id, model, tokenizer, model_config)

            # Add to loaded models with lock
            with self._lock:
                self.loaded_models[model_id] = loaded

            logger.info(f"Model '{model_id}' loaded successfully")
            return loaded

        finally:
            # Always remove from loading set
            with self._lock:
                self._loading.discard(model_id)

    def _load_lora_model(
        self,
        config: ModelConfig,
        device: str,
        quantization_config
    ):
        """Load a LoRA adapter model"""
        # Clear memory before loading
        clear_gpu_memory()

        logger.info(f"Loading base model: {config.base_model}")

        # Determine device map - if specific device given, use it
        if device.startswith("cuda:"):
            device_map = {"": device}
        elif device == "cuda":
            device_map = "auto"
        else:
            device_map = device

        # Load base model
        # TODO: trust_remote_code=True allows arbitrary code execution from model repos.
        # Make this a per-model config option for models that require it.
        model = AutoModelForCausalLM.from_pretrained(
            config.base_model,
            torch_dtype=torch.bfloat16,
            device_map=device_map,
            quantization_config=quantization_config,
            trust_remote_code=True,
            low_cpu_mem_usage=True,
        )

        # Load tokenizer from adapter path (has the chat template)
        tokenizer = AutoTokenizer.from_pretrained(
            config.path,
            trust_remote_code=True,
        )

        logger.info(f"Loading LoRA adapter: {config.path}")
        model = PeftModel.from_pretrained(model, config.path)

        return model, tokenizer

    def _load_standard_model(
        self,
        config: ModelConfig,
        device: str,
        quantization_config
    ):
        """Load a standard HuggingFace model"""
        path = config.path

        logger.info(f"Loading model: {path}")

        model = AutoModelForCausalLM.from_pretrained(
            path,
            torch_dtype=torch.bfloat16,
            device_map="auto" if device == "cuda" else device,
            quantization_config=quantization_config,
            trust_remote_code=True,
        )

        tokenizer = AutoTokenizer.from_pretrained(
            path,
            trust_remote_code=True,
        )

        return model, tokenizer

    def unload_model(self, model_id: str) -> dict:
        """Unload a model from memory and return memory stats. Thread-safe."""
        with self._lock:
            if model_id not in self.loaded_models:
                return {"success": False, "error": "Model not loaded"}

            # Remove from dict first to prevent other threads from using it
            loaded_model = self.loaded_models.pop(model_id)

        # Unload outside lock (slow GPU operations)
        memory_stats = loaded_model.unload()

        # Final cleanup
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return {
            "success": True,
            "model_id": model_id,
            **memory_stats
        }

    def check_idle_models(self) -> list[dict]:
        """Check for and unload models that have been idle too long.
        Returns list of unloaded model info. Thread-safe."""
        idle_timeout = self.config.idle_timeout
        now = time.time()
        unloaded = []

        # Get list of idle models with lock (snapshot to avoid race conditions)
        with self._lock:
            idle_models = [
                (model_id, now - model.last_used_at)
                for model_id, model in self.loaded_models.items()
                if (now - model.last_used_at) > idle_timeout
            ]

        # Unload each idle model (unload_model handles its own locking)
        for model_id, idle_time in idle_models:
            logger.info(f"Unloading idle model '{model_id}' (idle for {idle_time:.0f}s)")
            result = self.unload_model(model_id)
            if result.get("success"):
                logger.info(
                    f"Model '{model_id}' unloaded, freed {result.get('memory_freed_gb', 0)}GB"
                )
                unloaded.append({
                    "model_id": model_id,
                    "idle_time": idle_time,
                    "memory_freed_gb": result.get("memory_freed_gb", 0)
                })
            else:
                logger.error(f"Failed to unload model '{model_id}': {result.get('error')}")

        return unloaded


# Global model manager instance
_manager: Optional[ModelManager] = None


def get_model_manager() -> ModelManager:
    global _manager
    if _manager is None:
        _manager = ModelManager()
    return _manager

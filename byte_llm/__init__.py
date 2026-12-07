"""Byte-level multi-token LLM. Import submodules directly:

    from byte_llm.model import ByteMultiTokenLM, ModelConfig
    from byte_llm.train import TrainConfig, train
    from byte_llm.inference import load_model, generate
"""
from .model import NUM_BYTES, ByteEncoder, ByteMultiTokenLM, ModelConfig

__all__ = ["NUM_BYTES", "ByteEncoder", "ByteMultiTokenLM", "ModelConfig"]

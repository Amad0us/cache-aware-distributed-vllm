import torch
from torch import nn


class RotaryEmbedding(nn.Module):
    def __init__(self, head_size, rotary_dim, max_position_embeddings, base):
        super().__init__()
        if not 0 < rotary_dim <= head_size or rotary_dim % 2:
            raise ValueError("rotary_dim must be positive, even and no larger than head_size")
        if rotary_dim != head_size:
            raise ValueError("Fused RoPE requires full head rotation")
        self.head_size, self.rotary_dim = head_size, rotary_dim
        frequencies = 1.0 / (
            base ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32) / rotary_dim)
        )
        angles = torch.outer(
            torch.arange(max_position_embeddings, dtype=torch.float32), frequencies
        )
        self.register_buffer(
            "cos_sin_cache", torch.cat((angles.cos(), angles.sin()), -1), persistent=False
        )

    def _apply(self, fn, recurse=True):
        # fn:对tensor执行的转换函数，如精度转换、设备转换
        # recurse:是否递归处理所有子模块
        cache = self.cos_sin_cache # 保存对原始cpu上数据的引用，没有复制tensor
        super()._apply(fn, recurse)
        self.cos_sin_cache = cache.to(device=self.cos_sin_cache.device) # 使gpu上的buffer精度无损
        # 这样做是为了使得model.to之后，对应的cos_sin_cache其精度不随着model的其他参数的精度缩减而缩减
        # 为了保证其在后续应用于位置编码时不发生精度损失，仍维持在fp32
        return self
    # model.to()时，PyTorch 内部会递归调用各个子模块的 _apply() 方法

    @classmethod
    def from_config(cls, config):
        parameters = (
            getattr(config, "rope_parameters", None) or getattr(config, "rope_scaling", None) or {}
        )
        if parameters.get("rope_type", parameters.get("type", "default")) != "default":
            raise ValueError("This tutorial implements default RoPE only")
        head_dim = (
            getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        )
        theta = parameters.get("rope_theta", getattr(config, "rope_theta", 1_000_000))
        return cls(head_dim, head_dim, config.max_position_embeddings, theta)

    def forward(self, positions, query, key):
        return torch.ops.vllm.rotary_embedding(
            query, key, positions, self.cos_sin_cache, self.head_size
        )

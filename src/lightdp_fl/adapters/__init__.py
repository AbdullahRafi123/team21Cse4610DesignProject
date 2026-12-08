"""Parameter-efficient federated fine-tuning: LoRA, FFA-LoRA, Dynamic FFA-LoRA.

Modules
-------
lora    LoRA convolution layer with seeded, optionally frozen ``A``.
resnet  ResNet-18 layer4 + head model over cached layer3 activations.
rank    Server-side rank controller for Dynamic FFA-LoRA.
codec   Download/upload/global parameter layouts for every method.
"""
from .codec import ParameterCodec, apply_gradient_masks, array_bytes, mask_per_example_gradients
from .lora import LoRAConv2d, lora_modules
from .rank import LayerRank, RankController, RankPlan, RankSettings

__all__ = [
    "LayerRank",
    "LoRAConv2d",
    "ParameterCodec",
    "RankController",
    "RankPlan",
    "RankSettings",
    "apply_gradient_masks",
    "array_bytes",
    "lora_modules",
    "mask_per_example_gradients",
]

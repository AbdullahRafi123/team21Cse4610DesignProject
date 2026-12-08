# References

Cite these when reporting work based on this repository. Confirm the exact
version, license and terms of each asset before redistribution.

## Methods

* **FedAvg.** H. B. McMahan, E. Moore, D. Ramage, S. Hampson, B. Agüera y
  Arcas. *Communication-Efficient Learning of Deep Networks from
  Decentralized Data.* AISTATS 2017.
  <https://proceedings.mlr.press/v54/mcmahan17a.html>
* **LoRA.** E. J. Hu, Y. Shen, P. Wallis, Z. Allen-Zhu, Y. Li, S. Wang,
  L. Wang, W. Chen. *LoRA: Low-Rank Adaptation of Large Language Models.*
  ICLR 2022. <https://arxiv.org/abs/2106.09685>
* **FFA-LoRA (base paper).** Y. Sun, Z. Li, Y. Li, B. Ding. *Improving LoRA
  in Privacy-preserving Federated Learning.* ICLR 2024.
  <https://arxiv.org/abs/2403.12313>
* **Fed-DLoRA (motivation).** H. Li, J. Zhao, H. Quan, X. Wang. *Fed-DLoRA:
  Efficient Wireless Federated Learning with Dynamic Low-Rank Adaptation.*
  arXiv:2604.24103, 2026 (preprint). <https://arxiv.org/abs/2604.24103>.
  Only the general dynamic-rank idea is borrowed. Its rank, vehicle-selection
  and bandwidth optimizer is not implemented here.
* **ResNet.** K. He, X. Zhang, S. Ren, J. Sun. *Deep Residual Learning for
  Image Recognition.* CVPR 2016.

## Frameworks, data, and weights

* **Flower.** D. J. Beutel et al. *Flower: A Friendly Federated Learning
  Research Framework.* arXiv:2007.14390. <https://flower.ai>
* **CIFAR-10.** A. Krizhevsky. *Learning Multiple Layers of Features from
  Tiny Images.* 2009. <https://www.cs.toronto.edu/~kriz/cifar.html>
* **Pretrained weights.** torchvision `ResNet18_Weights.IMAGENET1K_V1`
  (ImageNet-1k). Record the torchvision version from `run_config.json`.
* **PyTorch.** A. Paszke et al. *PyTorch: An Imperative Style,
  High-Performance Deep Learning Library.* NeurIPS 2019.

## Project-internal methods

* **LightDP / SMPC-DP** calibration and masking are adapted from the
  project's source notebook (`notebooks/reference/`). They are research
  simulations, not production cryptography.
* **Dynamic FFA-LoRA** rank schedule: this project's design; see
  [DYNAMIC_FFA_LORA.md](DYNAMIC_FFA_LORA.md).

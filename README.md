# Half-ResNet18 Image Classifier — Under a Strict Time Budget

A reduced-width ResNet18 convolutional network trained **from scratch in under
5 minutes** on a single GPU, reaching **87% test accuracy** on a 14-class,
32×32 grayscale image classification task. The project is a study in
training-efficiency engineering: given a hard wall-clock budget, how much
accuracy can a from-scratch CNN recover through architecture and optimizer
choices alone, with no pretraining and no external data?

---

## Constraints

- **Time budget:** < 5 minutes total (data loading + training + inference),
  measured end-to-end on a single GPU.
- **No pretrained weights.** The network is trained entirely from random
  initialization.
- **Task:** 14-class classification, 32×32 grayscale images.

---

## Approach

Rather than shrinking the dataset or cutting corners on evaluation, the time
budget is met by combining several complementary efficiency techniques:

| Technique | Purpose |
|---|---|
| **Reduced-width ResNet18** | Fewer channels per block than the canonical ResNet18, cutting FLOPs and memory traffic while preserving the residual topology that makes deep-from-scratch training stable |
| **Automatic Mixed Precision (AMP)** | FP16 compute on tensor-core-capable hardware for faster forward/backward passes with minimal accuracy loss |
| **Channels-last memory format** | Reorders tensor memory layout to match how convolution kernels access data, improving throughput on modern GPUs |
| **OneCycleLR** | A single-cycle learning-rate schedule (warmup → peak → annealed decay) that reaches good minima in far fewer epochs than a fixed or step-decayed LR |
| **Stochastic Weight Averaging (SWA)** | Averages weights over the later training iterations to land in a flatter, better-generalizing region of the loss landscape, cheaply |
| **10-view Test-Time Augmentation (TTA)** | Averages predictions over 10 augmented views of each test image (crops/flips) to recover accuracy lost to the compressed training schedule |

Together, these let the model use its limited training time efficiently
instead of trading off task difficulty.

---

## Results

| Metric | Value |
|---|---:|
| **Test accuracy** | **87%** |
| Classes | 14 |
| Image size | 32×32 (grayscale) |
| Training time | < 5 minutes (single GPU, end-to-end) |
| Pretraining | None (trained from scratch) |

---

## Why this is harder than it looks

A from-scratch CNN normally needs dozens of epochs and a generous LR schedule
to converge well. Compressing that into a few minutes means every design
choice has to earn its keep:

- **AMP + channels-last** buy raw throughput without touching the training
  dynamics.
- **OneCycleLR** is what actually makes few-epoch convergence viable — it
  lets the model take large steps early and settle late, rather than
  wasting the limited epoch budget on a slow warmup.
- **SWA** and **TTA** are both "free" accuracy: SWA costs a few extra
  weight-averaging steps during training, and TTA only adds inference-time
  compute — neither touches the training-time budget, which is the binding
  constraint here.

## Repo Contents

```
train.py / notebook   # model definition, AMP + channels-last training loop,
                       # OneCycleLR schedule, SWA, TTA inference
README.md
```

## Possible extensions

- **Knowledge distillation** from a larger, fully-trained ResNet18 teacher
  to see how much of the gap to a full-budget model can be closed.
- **Structured pruning** on top of the reduced-width backbone to push the
  time budget down further.
- **Different augmentation policies** (e.g. RandAugment) swapped into the
  TTA step to see if training-cheap, inference-only augmentation choices
  move accuracy further.

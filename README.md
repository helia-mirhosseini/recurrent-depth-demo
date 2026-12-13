<div align="center">

# Recurrent Depth · Beyond Fixed Layers

**Can a small Transformer benefit from thinking longer?**

An experimental study of weight sharing, test-time compute and algorithmic length generalization.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Apple Silicon](https://img.shields.io/badge/Apple_Silicon-MPS-526D82?style=flat-square)
![Research](https://img.shields.io/badge/Research-Exploratory-287D79?style=flat-square)

[Architecture](#architecture) · [Results](#experimental-results) · [Failure analysis](#failure-analysis) · [Reproduce](#reproduce-the-experiment)

| **50,000** | **+6.36 pp** | **1–8 loops** |
| :---: | :---: | :---: |
| Training examples | Moderate extrapolation gain over baseline | Evaluated recurrence range |

</div>

---

## Overview

This small-scale PyTorch experiment investigates whether repeated application of a shared Transformer block improves structural reasoning without introducing a separate set of weights for every additional computation step.

Inspired by *Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach* (Geiping et al., NeurIPS 2025), it compares a standard encoder-only Transformer with a recurrent-depth variant on balanced-parentheses classification. It is an independent educational experiment, not an official implementation or reproduction of the paper.

> [!NOTE]
> **Key finding:** recurrence improved moderate length extrapolation, but additional loops reduced accuracy and increased latency. Neither architecture reliably generalized to the longest sequences.

## Architecture

```mermaid
flowchart TD
    subgraph A[Standard Transformer]
        direction TB
        A0[Input and sinusoidal encoding] --> A1[Layer 1]
        A1 --> A2[Layer 2]
        A2 --> A3[Layer 3]
        A3 --> A4[Layer 4]
        A4 --> A5[CLS and linear classifier]
    end
    subgraph B[Recurrent-depth Transformer]
        direction TB
        B0[Input and sinusoidal encoding] --> B1[Prelude block]
        B1 --> B2[Shared Transformer block]
        B2 -->|Repeat with same weights| B2
        B2 --> B3[Coda block]
        B3 --> B4[Classifier]
    end
    classDef base fill:#dce7f1,stroke:#52789a,color:#182c40;
    classDef recur fill:#dceee8,stroke:#378477,color:#183d37;
    class A1,A2,A3,A4 base;
    class B1,B2,B3 recur;
```

The baseline uses four independently parameterized Transformer layers. The recurrent variant uses a prelude, one repeatedly executed shared block and a coda. The recurrent block executes a randomly selected 1–4 times during training; the same checkpoint is evaluated at 1, 2, 4, 6 and 8 loops.

Both models use sinusoidal positional encoding to avoid untrained learned position embeddings confounding length extrapolation.

## Experimental design

### Task · Balanced parentheses

The classifier determines whether a sequence has a nonnegative running bracket balance and ends with balance zero.

| Input | Target |
| --- | --- |
| `(()())` | Balanced |
| `(()` | Unbalanced |
| `())(()` | Unbalanced (hard negative) |
| `((())())` | Balanced |

Approximately 80% of unbalanced examples are hard negatives: the numbers of opening and closing parentheses match, but their order violates structural validity. This discourages a simple counting shortcut.

### Dataset

| Partition | Examples | Sequence length |
| --- | ---: | --- |
| Training | 50,000 | 8–32 |
| Validation | 5,000 | 8–32 |
| In-distribution test | 5,000 | 8–32 |
| Moderate extrapolation | 5,000 | 40–64 |
| Hard extrapolation | 5,000 | 80–128 |

Training examples are approximately evenly divided between balanced and unbalanced classes.

### Training configuration

| Setting | Value |
| --- | --- |
| Baseline embedding dimension | 128 |
| Baseline attention heads | 4 |
| Baseline feed-forward dimension | 256 |
| Baseline layers / dropout | 4 / 0.1 |
| Optimizer | AdamW |
| Learning rate / weight decay | 3e-4 / 1e-4 |
| Batch size / epochs | 128 / 10 |
| Gradient clipping | 1.0 |
| Objective | CrossEntropyLoss |
| Hardware | MacBook Air M4, 16 GB unified memory, PyTorch MPS |

Core training settings were shared where practical. No cloud GPU was required.

## Experimental results

### Baseline vs. best observed recurrent configuration

![Baseline vs recurrent](results/figures/03_baseline_vs_recurrent.png)

| Test length | Standard Transformer | Best recurrent | Loops | Difference (pp) |
| --- | ---: | ---: | ---: | ---: |
| 8–32 | **99.32%** | 98.66% | 2 | -0.66 |
| 40–64 | 55.74% | **62.10%** | 1 | +6.36 |
| 80–128 | 50.26% | **51.32%** | 2 | +1.06 |

Best validation accuracy: 99.22% for the baseline and 98.64% for the recurrent model. The best observed test configurations above are descriptive comparisons, not independently validated loop-selection policies.

### Accuracy as recurrence increases

![Accuracy vs loops](results/figures/01_accuracy_vs_loops.png)

| Loops | Length 8–32 | Length 40–64 | Length 80–128 |
| ---: | ---: | ---: | ---: |
| 1 | 98.18% | **62.10%** | 51.02% |
| 2 | **98.66%** | 61.64% | **51.32%** |
| 4 | 98.64% | 58.92% | 50.82% |
| 6 | 98.60% | 57.82% | 50.32% |
| 8 | 98.60% | 57.50% | 50.30% |

More recurrence was not automatically beneficial. Moderate extrapolation accuracy declined by 4.60 percentage points from one to eight loops; six and eight loops also exceed the training recurrence range.

### Compute–accuracy trade-off

![Latency vs loops](results/figures/02_latency_vs_loops.png)

| Loops | Accuracy (40–64) | Approx. latency/example |
| ---: | ---: | ---: |
| 1 | 62.10% | 0.306 ms |
| 2 | 61.64% | 0.380 ms |
| 4 | 58.92% | 0.538 ms |
| 6 | 57.82% | 0.692 ms |
| 8 | 57.50% | 0.854 ms |

Eight loops incurred approximately 2.79× the latency of one loop in this experiment, while yielding lower accuracy. These measurements compare recurrent configurations using the same synchronized evaluation procedure. A strict baseline-versus-recurrent latency comparison requires rerunning the baseline under that procedure.

## Failure analysis

![Balanced vs unbalanced](results/figures/06_balanced_vs_unbalanced.png)

Class-specific accuracy for sequence lengths 40–64:

| Loops | Balanced sequences | Unbalanced sequences |
| ---: | ---: | ---: |
| 1 | 30.24% | 93.96% |
| 2 | 29.12% | 94.16% |
| 4 | 23.28% | 94.56% |
| 6 | 20.76% | 94.88% |
| 8 | 20.12% | 94.88% |

The main failure mode is identifying valid long sequences rather than rejecting invalid ones. Hard-negative accuracy remains relatively high despite the overall decline. A possible explanation is that repeated processing reinforces an invalid-sequence prediction for unfamiliar inputs; this remains a hypothesis, not a demonstrated latent-state mechanism.

<details>
<summary>Additional experimental figures</summary>

### Hard-negative accuracy

![Hard negative accuracy](results/figures/04_hard_negative_accuracy.png)

### Training curves

![Training curves](results/figures/05_training_curves.png)

</details>

## Reproduce the experiment

Python 3.12 is recommended. The commands below follow the existing project documentation; a clean-environment execution check and locked dependencies remain future work.

```bash
git clone https://github.com/helia-mirhosseini/recurrent-depth-demo.git
cd recurrent-depth-demo
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch numpy pandas matplotlib
```

On Apple Silicon, check MPS availability:

```bash
python -c "import torch; print(torch.backends.mps.is_available())"
```

Run the experiment in order:

```bash
python data/generate_parentheses.py
python train.py
python evaluate.py
python train_recurrent.py
python evaluate_recurrent.py
python visualize_results.py
```

Baseline and recurrent outputs are stored under `results/baseline/` and `results/recurrent/`. Figures are generated from saved experiment JSON files and written to `results/figures/`.

<details>
<summary>Repository structure</summary>

```text
recurrent-depth-demo/
├── data/
│   ├── generate_parentheses.py
│   ├── dataset.py
│   └── generated/
├── models/
│   ├── baseline_transformer.py
│   └── recurrent_transformer.py
├── train.py
├── train_recurrent.py
├── evaluate.py
├── evaluate_recurrent.py
├── visualize_results.py
├── results/
│   ├── baseline/
│   ├── recurrent/
│   └── figures/
└── README.md
```

</details>

## Conclusions & limitations

- Weight sharing offers a parameter/computation trade-off, but this experiment does not quantify parameter savings or establish compute-matched superiority.
- Recurrent depth improved moderate extrapolation in this run, not robust algorithmic generalization: both models approached chance at lengths 80–128.
- Extra inference steps can reduce rather than improve accuracy.
- Results are based on a single primary training seed and a narrow synthetic task; the architectures are much smaller than modern language models.
- The models are not perfectly compute-matched, and latent-state dynamics were not directly analyzed.

## Research & engineering roadmap

- [ ] Add a dependency manifest, automated tests and CI.
- [ ] Repeat experiments with at least three seeds; report mean and standard deviation.
- [ ] Match parameter and compute budgets and synchronize baseline latency measurement.
- [ ] Test wider recurrence-training ranges and adaptive halting.
- [ ] Analyze hidden-state convergence, drift and prediction changes across loops.
- [ ] Evaluate additional structured reasoning tasks and stronger length-generalization mechanisms.

## Inspiration

Geiping et al., *Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach*, NeurIPS 2025 (as cited in the original repository documentation).

This repository is an independent educational experiment, not an official implementation or reproduction of the original work.

---

<div align="center">

Efficient AI · Experimental deep learning · [Helia Mirhosseini](https://github.com/helia-mirhosseini)

</div>

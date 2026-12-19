# Accuracy–Efficiency Trade-offs of Parameter-Efficient Fine-Tuning for Image Classification

Deep Learning Project 3, Fall 2026  
Zilan Huang

## Research question

How much downstream classification accuracy can be retained while reducing the number of trainable parameters and training resources? How do the LoRA rank and the amount of labeled training data affect this trade-off?

## Methods

All methods start from the same ImageNet-pretrained DeiT-Tiny backbone and use an identically initialized 10-class classifier. The input resolution is reduced to 128 × 128 to reduce the computational budget. The pretrained positional embeddings are adapted by timm when loading the model.

- Full fine-tuning: train the entire backbone and classifier.
- Head-only: freeze the backbone and train the classifier.
- LoRA: freeze the original backbone, add trainable low-rank matrices to the combined query/key/value linear projection in every transformer block, and train the classifier. The adapted projection is `Wx + b + (alpha/r) * B(A(x))`, where `alpha = r`. The B matrix is initialized to zero, so the initial projection is unchanged. This is a manually implemented LoRA variant on the combined QKV projection, not a reproduction of the original language-model experiments.

The full and head-only methods are baselines. The independent investigation applies the low-rank adaptation to a small vision transformer and studies its rank and data dependence.

## Setup

The reported experiments were run on Windows 11 with Python 3.12.2, PyTorch 2.9.1+cu128, torchvision 0.24.1+cu128, timm 1.0.31, and an NVIDIA GeForce RTX 3060 Laptop GPU. Python 3.12 is the intended local environment. Use a CUDA-enabled PyTorch installation with a compatible torchvision build; see https://pytorch.org/get-started/locally/ if needed.

Check the existing GPU installation first:

```powershell
python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA unavailable')"
python -m pip install "timm>=1.0.16,<2" numpy matplotlib
```

If installing into a clean virtual environment, install matching CUDA-enabled torch and torchvision first, then `python -m pip install -r requirements.txt`.

The first run downloads CIFAR-10 using torchvision and the pretrained model using timm. An internet connection is required for these downloads. No dataset submission is necessary.

If the original CIFAR-10 download fails with an SSL certificate error, download the identical archive from the [Zenodo mirror](https://zenodo.org/records/10089977) and check its MD5 before running training. This was the download method used for the reported experiments. On Windows:

```powershell
New-Item -ItemType Directory -Force data
curl.exe -L --fail "https://zenodo.org/records/10089977/files/cifar-10-python.tar.gz?download=1" -o "data\cifar-10-python.tar.gz"
Get-FileHash .\data\cifar-10-python.tar.gz -Algorithm MD5
```

Expected MD5: `C58F30108F718F92721AF3B95E74349A`. Only proceed when the value matches. torchvision then checks and extracts the local archive. Do not disable SSL verification.

## Running the experiments

Run all commands from the repository root.

### Smoke test (not a report experiment)

```powershell
python train.py --profile smoke
python analyze.py --results results_smoke
```

The smoke test uses 100 training, 100 validation, and 100 test examples with one epoch for each method. Its results are kept separately and must not be mixed with the report experiments.

### Main experiment

```powershell
python train.py --profile main
```

Compare head-only, full fine-tuning, and LoRA rank 8 using 5,000 training examples.

### Controlled experiment 1: rank sweep

```powershell
python train.py --profile rank
```

Compare LoRA ranks 2, 8 and 16, holding the dataset, training budget and other settings constant. Rank 8 comes from the main experiment.

### Controlled experiment 2: data availability

```powershell
python train.py --profile data
```

Compare all three methods with 1,000 and 5,000 training examples. The 1,000 examples are a class-balanced subset of the 5,000 examples, and the larger set comes from the main experiment.

### Repeat main experiment with a second seed

```powershell
python train.py --profile repeat
```

This repeats the main comparison using seed 43 rather than seed 42. Data partitioning is fixed across seeds while classifier initialization, data shuffling, augmentation and LoRA initialization vary. Both seeds 42 and 43 were completed for the main comparison.

### Gather the results

```powershell
python analyze.py
```

Completed runs are skipped by default, so interrupted runs can be restarted. The `--profile all` option runs main, rank and data experiments together (seed 42 by default). Use `--overwrite` only to intentionally replace existing completed runs. A run that was interrupted before writing summary.json starts again from epoch 1.

Default batch size is 32. If GPU memory is insufficient, use `--batch-size 16` (or 8) for **every** formal experiment and keep results in a new output folder to avoid mixing configurations. Inspect the smoke test first. Keep other configuration changes consistent; adjust the README and report to reflect the actual settings.

## Experimental protocol

- Dataset: CIFAR-10. Source: https://www.cs.toronto.edu/~kriz/cifar.html
- Training: fixed class-balanced subsets of the official training split (5,000 and 1,000 images).
- Validation: 1,000 disjoint examples from the official training split; test: fixed class-balanced 2,000-example subset from the separate official test split.
- Split seed: 2026; primary training seed: 42; repeat training seed: 43.
- Best checkpoint selected by validation accuracy, evaluated on the test subset once per run. Test accuracy is not used for training or checkpoint selection.
- Input: 128 × 128, ImageNet normalization; training augmentation is random crop and horizontal flip, evaluation is deterministic.
- Optimizer: AdamW, learning rate 0.0003, weight decay 0.0001, batch size 32, five epochs per formal experiment.
- Metrics: accuracy, loss, trainable parameter count and fraction, training-loop elapsed time (including data loading and excluding validation/test), and peak GPU allocated memory during training (not total system VRAM). CUDA AMP is used for all GPU methods.
- Hardware and software versions are recorded automatically in each run's summary.json. CUDA random operations may not be bitwise deterministic.
- The same optimization settings are used across methods to isolate the differences, not individually tuned to maximize each method's accuracy. The two training-set sizes receive the same number of epochs, so the larger set also receives more optimization steps.

## Outputs

Each run generates a directory in `results/` (or `results_smoke/` for the smoke test):

- `summary.json`: quantitative metrics and actual configuration.
- `history.csv`: epoch-wise training/validation results, timing and memory.
- `test_predictions.csv`: predictions, true labels and confidence on the fixed test subset.
- `confusion_matrix.csv`, `confusion_matrix.png`: per-class errors.
- `failure_cases.png`: up to 12 highest-confidence incorrect predictions (if any).
- `split_indices.json`: exact dataset indices.

`analyze.py` creates `results/analysis/` with the aggregate summary, comparison charts, learning curves, rank and data-size plots when corresponding experiments exist, paired prediction analysis, and repeat-seed statistics if completed. The repository includes the actual output of all 11 completed formal runs.

## Observed results

All methods were evaluated on the same 2,000-image test subset.

| Method (5,000 training images) | Trainable parameters | Seed 42 | Seed 43 | Mean test accuracy |
|---|---:|---:|---:|---:|
| Head-only | 1,930 | 72.75% | 72.15% | 72.45% |
| Full fine-tuning | 5,501,002 | 82.15% | 80.45% | 81.30% |
| LoRA (rank 8) | 75,658 | 89.85% | 89.10% | 89.48% |

Rank 2, 8 and 16 achieved 89.20%, 89.85% and 89.40% test accuracy (seed 42). With 1,000 training images, head-only, full and LoRA rank 8 attained 52.45%, 78.00% and 77.05%, respectively. With 5,000 examples and the shared optimization settings, LoRA performed best across both seeds, but full fine-tuning was slightly better at the smaller data size. The same epoch budget gives the larger subset more optimizer steps; the result is not a pure sample-size effect. Only the three primary methods were repeated with a second seed. See [all metrics](results/analysis/summary.csv) and [paired error counts](results/analysis/pairwise_accuracy_counts.json) for details.

## Code organization

- `train.py`: LoRALinear implementation, model construction, data partitioning, training, evaluation and failure visualization.
- `analyze.py`: aggregation and visualization of completed runs.
- `requirements.txt`: dependencies.

Data and smoke-test output are omitted from Git. Keep the actual completed formal results in the repository so course staff can inspect them. Report the final configuration and limitations; test results are not a basis for claiming deployment latency or inference memory savings.

## References

1. Hu, E. J., et al. (2022). LoRA: Low-Rank Adaptation of Large Language Models. ICLR. https://arxiv.org/abs/2106.09685
2. Touvron, H., et al. (2021). Training data-efficient image transformers & distillation through attention. ICML. https://proceedings.mlr.press/v139/touvron21a.html
3. DeiT-Tiny pretrained timm model card: https://huggingface.co/timm/deit_tiny_patch16_224.fb_in1k
4. CIFAR-10 dataset: https://www.cs.toronto.edu/~kriz/cifar.html

## Acknowledgment

ChatGPT assisted with coding, experiment setup, and documentation. The author is responsible for running and verifying the experiments, understanding the implementation, and analyzing the observed results.

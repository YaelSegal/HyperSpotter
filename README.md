# HyperSpotter

**Authors:**  
Yael Segal-Feldman (segal.yael@campus.technion.ac.il)  
Joseph Keshet (jkeshet@technion.ac.il)

## Overview

This repository provides a PyTorch implementation of the paper **"Keyword Spotting with Hyper-Matched Filters for Small Footprint Devices"** ([paper]([https://arxiv.org/abs/2508.04857v1](https://www.sciencedirect.com/science/article/pii/S0885230826000495))). The implementation offers efficient keyword spotting capabilities designed for resource-constrained environments.

## Requirements

- Python 3.10 or higher
- PyTorch and associated dependencies (see `requirements.txt`)

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/YaelSegal/HyperSpotter
   cd HyperSpotter
   ```

2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

The repository includes an `inference.py` script for performing keyword spotting on audio files. The script accepts the following command-line parameters:

### Required Parameters

- `csv_filename`: Path to a CSV file containing an "audio_path" column with paths to audio files for keyword detection
- `out_filename`: Output file path for saving prediction results
- `exp_type`: Model architecture type. Options: `whisper_hyper`, `conformer_hyper`
- `initmodel`: Path to the pre-trained model checkpoint file
- `keywords`: Keyword specification. Accepts either:
  - Comma-separated list of keywords
  - Path to a text file containing one keyword per line
- `device`: Computation device. Options: `cpu`, `gpu`

### Optional Parameters

Additional parameters for performance tuning:
- `batch_size`: Controls the batch size for audio processing
- `num_workers`: Number of worker processes for data loading

### Example Usage

```bash
python inference.py \
  --csv_filename input_audio_list.csv \
  --out_filename predictions.txt \
  --exp_type whisper_hyper \
  --initmodel path/to/model.pth \
  --keywords "hello,world,keyword" \
  --device cpu
```

## Pre-trained Models

Pre-trained model weights are available for download:

- **Conformer-based HyperSpotter**: [Download](https://drive.google.com/file/d/1ibNoWO2zdaOlRI1CZ4uuHm1Stc_wB_cK/view?usp=sharing)
- **Whisper-based HyperSpotter**: [Download](https://drive.google.com/file/d/1kx0PgFg3qFQ70hbPuHZhmpI4gtzBfkWT/view?usp=sharing)

## Citation

If you use this code in your research, please cite our paper:

```bibtex
@article{segal2026open,
  title={Open-vocabulary keyword spotting with hyper-matched filters for small footprint devices},
  author={Segal-Feldman, Yael and Bradlow, Ann R and Goldrick, Matthew and Keshet, Joseph},
  journal={Computer Speech \& Language},
  pages={101986},
  year={2026},
  publisher={Elsevier}
}

```

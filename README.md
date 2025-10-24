# Cuneiform Glyph Diffusion

![Generated glyph grid](image.png)

## Overview
This project trains a denoising diffusion probabilistic model (DDPM) to synthesize grayscale renderings of Sumerian cuneiform glyphs. The notebook in this repository walks end-to-end through:
- unpacking the curated dataset of 50k glyph tiles
- constructing an unconditional U-Net diffusion model with Hugging Face Diffusers
- orchestrating distributed-friendly training loops via Accelerate
- exporting checkpoints per-epoch and sampling with custom inference schedulers

For additional design notes, diagrams, and dataset preparation details, consult `Cuneiform End to End Documentation.pdf`.

## Environment
- Python 3.10+
- CUDA-capable GPU with at least 8 GB VRAM recommended
- Core libraries: `diffusers`, `accelerate`, `torch`, `torchvision`, `datasets`, `tqdm`, `safetensors`

```bash
pip install diffusers accelerate transformers torch torchvision datasets tqdm safetensors
```

## Dataset
The notebook expects a ZIP archive named `cuneiform_dataset_50k.zip`. When executed, it extracts into a `data/` directory and loads grayscale glyph tiles, resizing each to 128x128 and normalizing to [-1, 1]. Update the paths inside the notebook if your archive lives elsewhere.

## Training
Training is managed by `train_loop` inside `cuneiform_notebook.ipynb`:
1. Instantiate `LocalDataset` to stream images from `data/`.
2. Configure the U-Net backbone (`UNet2DModel`) and DDPM scheduler.
3. Launch `accelerate.notebook_launcher` to support multi-GPU/precision strategies.
4. Persist checkpoints under `checkpoints/epoch_{N}` each epoch.

Adjust the `TrainingConfig` dataclass in the notebook to experiment with batch size, epochs, learning rate, or scheduler warmup steps.

## Sampling & Evaluation
Post-training, the notebook demonstrates several inference flows:
- Restoring checkpoints with either `.bin` or `.safetensors` weights
- Swapping in a `DPMSolverMultistepScheduler` for faster sampling
- Generating stepwise grids that compare different numbers of denoising steps, saved as `diffusion_steps_visualization_epoch10.png`

Modify the provided `make_labeled_grid` helper to create custom comparison panels for reports.

## Repository Layout
- `cuneiform_notebook.ipynb` — primary experimentation notebook
- `image.png` — teaser grid of generated glyphs (see thumbnail above)
- `Cuneiform End to End Documentation.pdf` — extended technical documentation
- `.vscode/` — editor configuration

## Roadmap
- Integrate classifier-free guidance for conditional glyph synthesis
- Automate dataset ingestion via Hugging Face `Dataset` objects
- Package training scripts outside the notebook for CLI execution

## License
See the upstream GitHub repository for licensing information. Update this section once a license is finalized.

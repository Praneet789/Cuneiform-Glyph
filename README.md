# Cuneiform Glyph Diffusion

> Diffusion-powered synthesis of ancient Mesopotamian glyphs, trained end-to-end in a single notebook.

![Generated glyph grid](image.png)

## Contents
- [Highlights](#highlights)
- [Quickstart](#quickstart)
- [Dataset](#dataset)
- [Training Pipeline](#training-pipeline)
- [Sampling Gallery](#sampling-gallery)
- [Project Layout](#project-layout)
- [Roadmap](#roadmap)
- [License](#license)

## Highlights
- Curated set of 50k grayscale cuneiform tiles prepared for 128x128 diffusion training
- Hugging Face Diffusers plus Accelerate stack with mixed-precision and checkpointing baked in
- Supports fast sampling via DPMSolver schedulers without retraining
- Companion PDF (`Cuneiform End to End Documentation.pdf`) with architecture notes, data prep, and visuals

## Quickstart
```bash
git clone https://github.com/Praneet789/Cuneiform-Glyph.git
cd Cuneiform-Glyph
python -m venv .venv
.\.venv\Scripts\activate
pip install diffusers accelerate transformers torch torchvision datasets tqdm safetensors
```

Open `cuneiform_notebook.ipynb` and run the notebook cells in order. The first section extracts `cuneiform_dataset_50k.zip` into `data/` and verifies that image tiles are available.

### Runtime Checklist
- Python 3.10+
- CUDA-capable GPU with 8 GB VRAM (or adjust batch size for smaller cards)
- Ensure `accelerate` is configured (`accelerate config` if running outside notebooks)

## Dataset
- Input: ZIP archive `cuneiform_dataset_50k.zip`
- Output: `data/` directory containing glyph PNGs
- Preprocessing: resize to 128x128, normalize to [-1, 1], convert to single-channel tensors

Update the dataset path in the notebook if your archive is stored elsewhere. The `LocalDataset` class handles recursive discovery with case-insensitive extension matching.

## Training Pipeline

```
Dataset -> LocalDataset -> DataLoader -> UNet2DModel -> DDPM Noise -> Accelerator Loop -> Checkpoints
```

Key steps (see notebook cells 3-12):
1. Configure hyperparameters via `TrainingConfig`
2. Instantiate the U-Net backbone and `DDPMScheduler`
3. Launch `train_loop` through `accelerate.notebook_launcher`
4. Persist model and scheduler state in `checkpoints/epoch_{N}` each epoch

Experiment with scheduler warmup, batch size, and precision modes to balance quality and throughput.

## Sampling Gallery
- Restore checkpoints via `DDPMPipeline.from_pretrained`
- Switch to `DPMSolverMultistepScheduler` for efficient inference
- Generate comparison grids with `make_labeled_grid`
- Example artifact: `diffusion_steps_visualization_epoch10.png` (step-wise denoising progression)

These routines double as evaluation checkpoints; reuse them to create visual baselines between training runs.

## Project Layout
- `cuneiform_notebook.ipynb` - end-to-end workflow for data prep, training, and sampling
- `image.png` - teaser grid of generated glyphs featured above
- `Cuneiform End to End Documentation.pdf` - extended methodology and architecture notes
- `.vscode/` - workspace conveniences (Jupyter defaults, formatting)

## Roadmap
- [ ] Integrate classifier-free guidance for conditional glyph synthesis
- [ ] Wrap dataset ingestion with Hugging Face `Dataset` objects for streaming
- [ ] Export notebook logic into modular training/inference scripts

## License
See the upstream GitHub repository for licensing information. Update this section once a license is finalized.

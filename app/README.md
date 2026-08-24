# Gradio Demo — Deployment Notes

## Hugging Face Spaces

This app runs on [Hugging Face Spaces](https://huggingface.co/spaces) (free tier).

### Setup

1. Create a new Space with the **Gradio** SDK.
2. Push this repo (or the `app/` directory) to the Space repository.
3. Upload trained model checkpoints to a Hugging Face model repo and set
   `MODEL_REPO` in the Space's environment variables.
4. The Space will install dependencies from `requirements.txt` (generated
   from `pyproject.toml`) and launch `app.py`.

### Environment variables

| Variable | Description |
|----------|-------------|
| `MODEL_REPO` | HuggingFace model repo containing trained checkpoints |
| `WANDB_API_KEY` | (optional) W&B key for run tracking from the demo |

### Hardware

Free-tier CPU is sufficient for the linear probe demo. For LoRA inference,
request a T4 GPU Space or quantize the model to int8 first.

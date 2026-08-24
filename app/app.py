"""Gradio demo for protein fitness prediction.

Accepts a protein sequence and returns fitness scores for a single mutation, all
mutations at a position (20-row table), or a full ``[L x 20]`` heatmap.

The demo defaults to the ESM-2 zero-shot masked-marginals scorer (no checkpoint
required); a trained linear-probe / LoRA checkpoint can be supplied instead. The
prediction helpers here are Gradio-agnostic (they only use ``src.inference.predict``),
so ``gradio`` is imported lazily inside :func:`build_interface` and is not needed to
import this module or run the helpers.
"""

from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd

from src.inference.predict import score_full_heatmap, score_position, score_single_mutation
from src.models.zero_shot import AMINO_ACIDS

logger = logging.getLogger(__name__)

GITHUB_URL = "https://github.com/flashyash/protein-fitness-esm2"

# TEM-1 β-lactamase (BLAT_ECOLX) — the calibration protein, handy as an example.
EXAMPLE_SEQUENCES: dict[str, str] = {
    "TEM-1 β-lactamase (BLAT_ECOLX)": (
        "MSIQHFRVALIPFFAAFCLPVFAHPETLVKVKDAEDQLGARVGYIELDLNSGKILESFRPEERFPMMSTFKVLLCG"
        "AVLSRIDAGQEQLGRRIHYSQNDLVEYSPVTEKHLTDGMTVRELCSAAITMSDNTAANLLLTTIGGPKELTAFLHN"
        "MGDHVTRLDRWEPELNEAIPNDERDTTMPVAMATTLRKLLTGELLTLASRQQLIDWMEADKVAGPLLRSALPAGWF"
        "IADKSGAGERGSRGIIAALGPDGKPSRIVVIYTTGSQATMDERNRQIAEIGASLIKHW"
    ),
}


def load_scorer(model_name: str = "facebook/esm2_t30_150M_UR50D", device: str | None = None):
    """Load the default zero-shot scorer (ESM-2 masked-marginals)."""
    from src.models.zero_shot import MaskedMarginalsScorer

    return MaskedMarginalsScorer(model_name, device=device)


# --- Gradio-agnostic prediction helpers (unit-testable without gradio) -------- #


def predict_single(scorer, sequence: str, mutation_str: str) -> str:
    """Score one mutation and return a human-readable string."""
    sequence = "".join(sequence.split()).upper()
    score = score_single_mutation(sequence, mutation_str, scorer)
    return f"{mutation_str}: predicted fitness score = {score:.4f} (higher = more fit)"


def predict_position(scorer, sequence: str, position_1indexed: int) -> pd.DataFrame:
    """Score all 20 amino acids at a position; returns a sorted 20-row table."""
    sequence = "".join(sequence.split()).upper()
    return score_position(sequence, int(position_1indexed), scorer)


def predict_heatmap(scorer, sequence: str) -> np.ndarray:
    """Return the ``[L x 20]`` score matrix (rows = positions, cols = AMINO_ACIDS)."""
    sequence = "".join(sequence.split()).upper()
    return score_full_heatmap(sequence, scorer)


def heatmap_figure(scorer, sequence: str):
    """Render the full heatmap as a matplotlib figure for the Gradio UI."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sequence = "".join(sequence.split()).upper()
    matrix = predict_heatmap(scorer, sequence)
    fig, ax = plt.subplots(figsize=(min(20, 0.25 * len(sequence) + 2), 6))
    im = ax.imshow(matrix.T, aspect="auto", cmap="RdBu_r", origin="lower")
    ax.set_yticks(range(len(AMINO_ACIDS)))
    ax.set_yticklabels(list(AMINO_ACIDS))
    ax.set_xlabel("Position")
    ax.set_ylabel("Mutant amino acid")
    fig.colorbar(im, ax=ax, label="Predicted fitness")
    fig.tight_layout()
    return fig


def build_interface(scorer):
    """Construct and return the Gradio Blocks interface for a loaded ``scorer``."""
    import gradio as gr

    example_seq = next(iter(EXAMPLE_SEQUENCES.values()))

    with gr.Blocks(title="Protein Fitness Prediction (ESM-2)") as demo:
        gr.Markdown(
            "# Protein Fitness Prediction with ESM-2\n"
            f"Predict single-substitution fitness effects. [Code & writeup]({GITHUB_URL})."
        )
        sequence = gr.Textbox(label="Protein sequence", value=example_seq, lines=4)

        with gr.Tab("Single mutation"):
            mut = gr.Textbox(label="Mutation (e.g. A42G, 1-indexed)", value="A42G")
            single_out = gr.Textbox(label="Result")
            gr.Button("Score").click(
                lambda s, m: predict_single(scorer, s, m), [sequence, mut], single_out
            )

        with gr.Tab("All mutations at a position"):
            pos = gr.Number(label="Position (1-indexed)", value=42, precision=0)
            pos_out = gr.Dataframe(label="Scores (sorted)")
            gr.Button("Scan position").click(
                lambda s, p: predict_position(scorer, s, p), [sequence, pos], pos_out
            )

        with gr.Tab("Full heatmap"):
            heatmap_out = gr.Plot(label="L x 20 fitness heatmap")
            gr.Button("Compute heatmap").click(
                lambda s: heatmap_figure(scorer, s), sequence, heatmap_out
            )

    return demo


def main() -> None:
    """Entry point: load the scorer and launch the demo."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="facebook/esm2_t30_150M_UR50D")
    parser.add_argument("--device", default=None)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()

    scorer = load_scorer(args.model, device=args.device)
    build_interface(scorer).launch(share=args.share)


if __name__ == "__main__":
    main()

"""Gradio demo for protein fitness prediction.

Deployed on Hugging Face Spaces. Accepts a protein sequence and returns
fitness scores for single mutations, all mutations at a position, or a
full [L x 20] heatmap across the protein.

Uses LoRA-tuned ESM-2 650M; the user can select which per-assay model to
apply (default: most similar protein by sequence identity).
"""

from __future__ import annotations

import logging

import gradio as gr
import numpy as np

from src.inference.predict import (
    PredictionMode,
    score_full_heatmap,
    score_position,
    score_single_mutation,
)

logger = logging.getLogger(__name__)

# Placeholder — replaced with real sequences at implementation time.
EXAMPLE_SEQUENCES: dict[str, str] = {
    "TEM-1 β-lactamase (BLAT_ECOLX)": "MSIQHFRVALIPFFAAFCLPVFAHPETLVKVKDAEDQLGARVGYIELDLNSGKILESFRPEERFPMMSTFKVLLCGAVLSRIDAGQEQLGRRIHYSQNDLVEYSPVTEKHLTDGMTVRELCSAAITMSDNTAANLLLTTIGGPKELTAFLHNMGDHVTRLDRWEPELNEAIPNDERDTTMPVAMATTLRKLLTGELLTLASRQQLIDWMEADKVAGPLLRSALPAGWFIADKSGAGERGSRGIIAALGPDGKPSRIVVIYTTGSQATMDERNRQIAEIGASLIKHW",
}

AVAILABLE_MODELS: list[str] = [
    "BLAT_ECOLX_Stiffler_2015 (TEM-1 β-lactamase)",
]


def predict(
    sequence: str,
    model_name: str,
    mode: str,
    mutation_str: str,
    position: int,
) -> tuple:
    """Gradio prediction callback.

    Args:
        sequence: Input protein sequence.
        model_name: Selected per-assay model.
        mode: One of 'Single mutation', 'All at position', 'Full heatmap'.
        mutation_str: Mutation string (e.g. 'A123G'), used when mode == 'Single mutation'.
        position: 1-indexed position, used when mode == 'All at position'.

    Returns:
        Tuple of Gradio output components.
    """
    raise NotImplementedError


def build_interface() -> gr.Blocks:
    """Construct and return the Gradio Blocks interface."""
    raise NotImplementedError


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    demo = build_interface()
    demo.launch()

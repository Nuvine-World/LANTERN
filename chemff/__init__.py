# chemff/__init__.py
# ChemFF — Combined Chemprop + Morgan Fingerprint feedforward model.
#
# Subpackages:
#   chemff.chemprop  — D-MPNN encoder (produces molecular graph embedding)
#   chemff.morgan    — Morgan fingerprint featurizer
#
# Root modules:
#   chemff.model     — ConcatFFN: concatenation + feedforward head
#   chemff.dataset   — MoleculeDataset: unified data loading for both branches
#   chemff.train     — training / evaluation loop
#   chemff.config    — default hyperparameter config

from .model import ConcatFFN
from .dataset import MoleculeDataset

__all__ = ["ConcatFFN", "MoleculeDataset"]

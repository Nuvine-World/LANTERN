# chemff/model.py
#
# BLUEPRINT — ConcatFFN: Combined Chemprop + Morgan → Feedforward Regressor
# ==========================================================================
# Purpose:
#   Concatenate the D-MPNN molecular embedding (from chemprop branch) with
#   the Morgan fingerprint vector, then pass through a feedforward network
#   to predict transfection efficiency.
#
# Architecture overview:
#
#   SMILES
#     │
#     ├─── [Chemprop D-MPNN] ──► embedding  (300-dim)  ─┐
#     │                                                  ├── cat ──► [FFN head] ──► ŷ
#     └─── [Morgan FP]        ──► fp vector (2048-dim) ─┘
#
#   concat_dim = chemprop_output_dim + morgan_n_bits = 300 + 2048 = 2348
#
#   FFN head (matching LANTERN's symmetric MLP style):
#     Linear(2348 → 1024) + ReLU + Dropout
#     Linear(1024 → 512)  + ReLU + Dropout
#     Linear(512  → 256)  + ReLU + Dropout
#     Linear(256  → 1)                          ← regression output
#
# Note on the chemprop branch:
#   Because D-MPNN takes variable-structure MolGraph inputs (not fixed tensors),
#   the forward pass assembles a batched graph internally before encoding.
#   When Option A (chemprop library) is used, pass the BatchMolGraph directly.
#   When Option B (from-scratch) is used, the graphs are collated inside
#   _encode_graphs() using the adjacency lists from MolGraph.
# ==========================================================================

from __future__ import annotations

import torch
import torch.nn as nn
from typing import List

from chemff.chemprop.model import ChempropEncoder
from chemff.chemprop.featurizer import MolGraph


class FeedforwardHead(nn.Module):
    """
    Feedforward regression head applied to the concatenated embedding.

    Parameters
    ----------
    input_dim    : int    — concat_dim (chemprop_dim + morgan_dim)
    hidden_layers: list[int]  — widths of hidden layers, e.g. [1024, 512, 256]
    dropout      : float  — dropout probability
    output_dim   : int    — 1 for regression
    """

    def __init__(
        self,
        input_dim: int,
        hidden_layers: List[int] = (1024, 512, 256),
        dropout: float = 0.1,
        output_dim: int = 1,
    ):
        super().__init__()
        layers = []
        prev_dim = input_dim
        for h_dim in hidden_layers:
            layers += [
                nn.Linear(prev_dim, h_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            ]
            prev_dim = h_dim
        layers.append(nn.Linear(prev_dim, output_dim))   # no activation on output
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : torch.Tensor, shape (batch_size, input_dim)

        Returns
        -------
        torch.Tensor, shape (batch_size, output_dim)
        """
        return self.network(x)


class ConcatFFN(nn.Module):
    """
    Full ChemFF model:
        Chemprop D-MPNN ──┐
                          ├── concat → FeedforwardHead → prediction
        Morgan FP      ───┘

    Parameters
    ----------
    chemprop_hidden_size : int   D-MPNN hidden/output dim.  Default 300.
    chemprop_depth       : int   Message-passing rounds.    Default 3.
    chemprop_dropout     : float                            Default 0.0.
    morgan_n_bits        : int   Morgan FP length.          Default 2048.
    ffn_hidden_layers    : list  FFN hidden widths.         Default [1024,512,256].
    ffn_dropout          : float                            Default 0.1.
    output_dim           : int   Regression output dim.     Default 1.

    Forward inputs
    --------------
    graphs     : list[MolGraph]
        One MolGraph per molecule in the batch (from MolecularGraphFeaturizer).
    morgan_fps : torch.Tensor, shape (batch_size, morgan_n_bits)
        Pre-computed Morgan fingerprint tensors (from MorganFeaturizer).

    Forward output
    --------------
    torch.Tensor, shape (batch_size, output_dim)
    """

    def __init__(
        self,
        chemprop_hidden_size: int = 300,
        chemprop_depth: int = 3,
        chemprop_dropout: float = 0.0,
        morgan_n_bits: int = 2048,
        ffn_hidden_layers: List[int] = (1024, 512, 256),
        ffn_dropout: float = 0.1,
        output_dim: int = 1,
    ):
        super().__init__()

        # ---- Branch 1: Chemprop D-MPNN ----
        self.chemprop_encoder = ChempropEncoder(
            hidden_size=chemprop_hidden_size,
            depth=chemprop_depth,
            dropout=chemprop_dropout,
            output_dim=chemprop_hidden_size,
        )

        # ---- Branch 2: Morgan fingerprint (no learned encoding — raw FP) ----
        # The Morgan FP is used directly as input. Optionally, add a learned
        # projection layer here to reduce dimensionality before concatenation:
        #
        # self.morgan_proj = nn.Sequential(
        #     nn.Linear(morgan_n_bits, chemprop_hidden_size),
        #     nn.ReLU(),
        # )
        # If using projection: concat_dim = 2 * chemprop_hidden_size
        # Otherwise:           concat_dim = chemprop_hidden_size + morgan_n_bits
        self.morgan_proj = None   # set to an nn.Module to enable projection

        concat_dim = chemprop_hidden_size + morgan_n_bits

        # ---- Combined feedforward head ----
        self.ffn_head = FeedforwardHead(
            input_dim=concat_dim,
            hidden_layers=list(ffn_hidden_layers),
            dropout=ffn_dropout,
            output_dim=output_dim,
        )

    def forward(
        self,
        graphs: List[MolGraph],
        morgan_fps: torch.Tensor,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        graphs     : list[MolGraph], length = batch_size
        morgan_fps : torch.Tensor, shape (batch_size, morgan_n_bits)

        Returns
        -------
        torch.Tensor, shape (batch_size, output_dim)
        """
        # ---- Encode molecular graphs with D-MPNN ----
        # TODO: implement _batch_graphs() to collate list[MolGraph] into
        #       the tensor inputs expected by ChempropEncoder.forward().
        #       When using the chemprop library, replace this with:
        #           from chemprop.data import BatchMolGraph
        #           batch_graph = BatchMolGraph(graphs)
        #           graph_emb = self.chemprop_encoder(batch_graph)
        f_atoms, f_bonds, a2b, b2a, b2revb, a_scope, b_scope = _batch_graphs(graphs)
        device = morgan_fps.device
        f_atoms  = f_atoms.to(device)
        f_bonds  = f_bonds.to(device)
        b2a      = b2a.to(device)
        b2revb   = b2revb.to(device)

        graph_emb = self.chemprop_encoder(
            f_atoms, f_bonds, a2b, b2a, b2revb, a_scope, b_scope
        )  # (batch_size, chemprop_hidden_size)

        # ---- Optionally project Morgan FP ----
        if self.morgan_proj is not None:
            morgan_emb = self.morgan_proj(morgan_fps)
        else:
            morgan_emb = morgan_fps   # (batch_size, morgan_n_bits)

        # ---- Concatenate and predict ----
        combined = torch.cat([graph_emb, morgan_emb], dim=1)  # (batch, concat_dim)
        return self.ffn_head(combined)                         # (batch, output_dim)


# ---------------------------------------------------------------------------
# Graph batching helper
# ---------------------------------------------------------------------------

def _batch_graphs(graphs: List[MolGraph]):
    """
    Collate a list of MolGraph objects into batched tensor inputs for
    ChempropEncoder.forward().

    This mirrors what chemprop's BatchMolGraph does internally:
      - Concatenate f_atoms and f_bonds across all molecules
      - Offset adjacency indices by cumulative atom/bond counts
      - Build a_scope and b_scope for per-molecule readout

    Returns
    -------
    f_atoms  : torch.Tensor  (total_atoms, ATOM_FDIM)
    f_bonds  : torch.Tensor  (total_bonds, ATOM_FDIM + BOND_FDIM)
    a2b      : list[list[int]]  (global adjacency, padded)
    b2a      : torch.Tensor  (total_bonds,)
    b2revb   : torch.Tensor  (total_bonds,)
    a_scope  : list[(start, size)]  per-molecule atom ranges
    b_scope  : list[(start, size)]  per-molecule bond ranges

    TODO: Implement this function.
          For now it raises NotImplementedError to mark it as a required step.
    """
    # TODO: implement batching
    #
    # Pseudocode:
    #   atom_offset = 0
    #   bond_offset = 0
    #   all_f_atoms, all_f_bonds = [], []
    #   all_a2b, all_b2a, all_b2revb = [], [], []
    #   a_scope, b_scope = [], []
    #
    #   for g in graphs:
    #       all_f_atoms.append(g.f_atoms)
    #       all_f_bonds.append(g.f_bonds)
    #
    #       for atom_incoming in g.a2b:
    #           all_a2b.append([b + bond_offset for b in atom_incoming])
    #       all_b2a.extend([a + atom_offset for a in g.b2a])
    #       all_b2revb.extend([b + bond_offset for b in g.b2revb])
    #
    #       a_scope.append((atom_offset, g.n_atoms))
    #       b_scope.append((bond_offset, g.n_bonds))
    #       atom_offset += g.n_atoms
    #       bond_offset += g.n_bonds
    #
    #   return (
    #       torch.tensor(np.vstack(all_f_atoms), dtype=torch.float32),
    #       torch.tensor(np.vstack(all_f_bonds), dtype=torch.float32),
    #       all_a2b,
    #       torch.tensor(all_b2a, dtype=torch.long),
    #       torch.tensor(all_b2revb, dtype=torch.long),
    #       a_scope, b_scope,
    #   )
    raise NotImplementedError(
        "_batch_graphs() must be implemented before training. "
        "See the pseudocode above, or use chemprop.data.BatchMolGraph."
    )

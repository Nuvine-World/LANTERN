# chemff/chemprop/model.py
#
# BLUEPRINT — Chemprop D-MPNN Encoder
# =====================================
# Purpose:
#   Implement the Directed Message Passing Neural Network (D-MPNN) from
#   chemprop (Yang et al., 2019, J. Chem. Inf. Model.) to produce a
#   fixed-length molecular embedding from a molecular graph.
#
# Paper reference (LANTERN_EXT):
#   The LANTERN extension uses chemprop as one of two parallel branches.
#   The D-MPNN output embedding is concatenated with Morgan fingerprints
#   and fed into a shared feedforward head (see chemff/train.py).
#
# Architecture summary:
#   Input  : MolGraph (atom features, bond features, adjacency)
#   Step 1 : Initialise directed-bond hidden states
#               h_{vw}^(0) = W_i · [x_v || e_{vw}]
#   Step 2 : T rounds of message passing (default T=3)
#               m_{vw}^(t) = Σ_{u ∈ N(v)\w} h_{uw}^(t-1)
#               h_{vw}^(t) = ReLU( h_{vw}^(0) + W_m · m_{vw}^(t) )
#   Step 3 : Readout (per-atom aggregation then global sum/mean)
#               m_v = Σ_{w ∈ N(v)} h_{vw}^(T)
#               h_v = ReLU( W_a · [x_v || m_v] )
#               h   = Σ_v h_v                     (sum pooling)
#   Step 4 : Feed-through layers (FFN) before output
#               z = W_2 · ReLU( W_1 · h )         (depth=2 FFN)
#
# Hyperparameters (defaults match chemprop paper / LANTERN usage):
#   hidden_size  = 300   (bond message dimension)
#   depth        = 3     (message-passing rounds)
#   dropout      = 0.0
#   atom_fdim    = 133   (from featurizer)
#   bond_fdim    = 14    (from featurizer)
#   ffn_hidden   = 300
#   ffn_depth    = 2
#   output_dim   = 300   (embedding dim fed into chemff concat layer)
#
# Dependencies:
#   Option A (recommended): pip install chemprop>=2.0
#       from chemprop.models import MPNN
#   Option B: implement from scratch using torch (see below)
# =====================================

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .featurizer import ATOM_FDIM, BOND_FDIM, MolGraph


# ---------------------------------------------------------------------------
# Option A — Thin wrapper around the official chemprop library
# ---------------------------------------------------------------------------
# Uncomment this block if chemprop is installed:
#
# try:
#     from chemprop.models import MPNN as _ChempropMPNN
#     from chemprop.nn import BondMessagePassing, SumAggregation, RegressionFFN
#
#     class ChempropEncoder(nn.Module):
#         """Wraps the official chemprop MPNN to expose only the encoder trunk."""
#
#         def __init__(self, hidden_size: int = 300, depth: int = 3,
#                      dropout: float = 0.0, output_dim: int = 300):
#             super().__init__()
#             mp = BondMessagePassing(d_h=hidden_size, depth=depth, dropout=dropout)
#             agg = SumAggregation()
#             # Use identity FFN so we get raw pooled embedding
#             self.mpnn = _ChempropMPNN(message_passing=mp, agg=agg,
#                                       ffn=nn.Identity())
#             self.output_dim = hidden_size
#
#         def forward(self, batch):
#             """
#             Parameters
#             ----------
#             batch : chemprop BatchMolGraph or list[MolGraph]
#             Returns
#             -------
#             torch.Tensor, shape (batch_size, output_dim)
#             """
#             return self.mpnn(batch)
#
# except ImportError:
#     pass  # fall through to Option B


# ---------------------------------------------------------------------------
# Option B — From-scratch D-MPNN (no chemprop library required)
# ---------------------------------------------------------------------------

class DMPNNLayer(nn.Module):
    """
    Single directed message-passing layer.

    Implements one round of:
        m_{vw} = Σ_{u ∈ N(v)\w} h_{uw}
        h_{vw} = ReLU( h0_{vw} + W_m · m_{vw} )

    Parameters
    ----------
    hidden_size : int
        Dimensionality of directed-bond hidden states.
    dropout : float
        Dropout probability applied after ReLU.
    """

    def __init__(self, hidden_size: int = 300, dropout: float = 0.0):
        super().__init__()
        self.W_m = nn.Linear(hidden_size, hidden_size, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        h: torch.Tensor,           # (n_bonds, hidden_size)  current bond states
        h0: torch.Tensor,          # (n_bonds, hidden_size)  initial bond states
        b2a: torch.Tensor,         # (n_bonds,)  source atom for each bond
        a2b: list[list[int]],      # adjacency: atom → incoming bond indices
        b2revb: torch.Tensor,      # (n_bonds,)  reverse bond index
    ) -> torch.Tensor:
        """
        Returns updated bond hidden states, shape (n_bonds, hidden_size).

        TODO: Implement the aggregation loop.
              For efficiency, replace the Python loop with scatter_add or
              torch_scatter if available.
        """
        n_bonds = h.size(0)
        # Aggregate messages: m[vw] = sum of h[uw] for all u in N(v) except w
        m = torch.zeros_like(h)  # (n_bonds, hidden_size)

        # TODO: vectorise with scatter operations
        for bond_idx in range(n_bonds):
            src_atom = b2a[bond_idx].item()
            rev_bond = b2revb[bond_idx].item()
            # Incoming bonds to src_atom, excluding the reverse of current bond
            incoming = [b for b in a2b[src_atom] if b != rev_bond]
            if incoming:
                m[bond_idx] = h[incoming].sum(dim=0)

        h_new = F.relu(h0 + self.W_m(m))
        h_new = self.dropout(h_new)
        return h_new


class ChempropEncoder(nn.Module):
    """
    D-MPNN encoder that converts a batched MolGraph into a molecular embedding.

    Parameters
    ----------
    hidden_size : int
        Dimensionality of bond hidden states and output embedding.  Default 300.
    depth : int
        Number of message-passing rounds T.  Default 3.
    dropout : float
        Dropout applied after each message-passing round and readout ReLU.
    atom_fdim : int
        Atom feature dimension (must match featurizer).
    bond_fdim : int
        Bond feature dimension (must match featurizer).
    output_dim : int
        Final output embedding dimension (equals hidden_size after readout FFN).

    Inputs
    ------
    f_atoms  : torch.Tensor, shape (total_atoms, atom_fdim)
        Concatenated atom features for all molecules in the batch.
    f_bonds  : torch.Tensor, shape (total_bonds, atom_fdim + bond_fdim)
        Concatenated bond features (source-atom || bond) for all molecules.
    a2b      : list[list[int]]   atom → incoming bond indices (padded batch)
    b2a      : torch.Tensor, shape (total_bonds,)
    b2revb   : torch.Tensor, shape (total_bonds,)
    a_scope  : list[(start, size)]  per-molecule atom ranges in the batch
    b_scope  : list[(start, size)]  per-molecule bond ranges in the batch

    Output
    ------
    torch.Tensor, shape (batch_size, output_dim)
        One embedding vector per molecule.
    """

    def __init__(
        self,
        hidden_size: int = 300,
        depth: int = 3,
        dropout: float = 0.0,
        atom_fdim: int = ATOM_FDIM,
        bond_fdim: int = BOND_FDIM,
        output_dim: int = 300,
    ):
        super().__init__()

        # Step 1: initialise bond hidden states
        # Input: [atom_features || bond_features]  dim = atom_fdim + bond_fdim
        self.W_i = nn.Linear(atom_fdim + bond_fdim, hidden_size, bias=False)

        # Step 2: message-passing layers (shared weights across T rounds)
        self.message_layers = nn.ModuleList([
            DMPNNLayer(hidden_size, dropout) for _ in range(depth)
        ])

        # Step 3: readout projection
        # Input: [atom_features || aggregated bond messages]  dim = atom_fdim + hidden_size
        self.W_a = nn.Linear(atom_fdim + hidden_size, hidden_size, bias=False)
        self.readout_dropout = nn.Dropout(dropout)

        # Step 4: two-layer FFN after pooling
        self.ffn = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, output_dim),
        )

        self.output_dim = output_dim

    def forward(
        self,
        f_atoms: torch.Tensor,
        f_bonds: torch.Tensor,
        a2b: list,
        b2a: torch.Tensor,
        b2revb: torch.Tensor,
        a_scope: list,
        b_scope: list,
    ) -> torch.Tensor:
        """
        Run D-MPNN encoding on a batch of molecules.

        Returns
        -------
        mol_vecs : torch.Tensor, shape (batch_size, output_dim)
        """
        # ---- Step 1: Initialise bond hidden states ----
        # TODO: ensure f_bonds is [f_atoms[src] || bond_feats] as per chemprop convention
        h0 = F.relu(self.W_i(f_bonds))   # (n_bonds, hidden_size)
        h  = h0.clone()

        # ---- Step 2: T rounds of message passing ----
        for layer in self.message_layers:
            h = layer(h, h0, b2a, a2b, b2revb)

        # ---- Step 3: Readout — aggregate bond states into atom embeddings ----
        # For each atom v: m_v = sum of h[vw] for w in N(v)
        # Then h_v = ReLU(W_a · [f_atom_v || m_v])
        n_atoms = f_atoms.size(0)
        atom_msgs = torch.zeros(n_atoms, h.size(1), device=h.device)

        # TODO: vectorise with scatter_add
        for atom_idx in range(n_atoms):
            incoming = a2b[atom_idx]
            if incoming:
                atom_msgs[atom_idx] = h[incoming].sum(dim=0)

        atom_h = F.relu(self.W_a(torch.cat([f_atoms, atom_msgs], dim=1)))
        atom_h = self.readout_dropout(atom_h)

        # ---- Global sum pooling (per molecule) ----
        mol_vecs = []
        for (a_start, a_size) in a_scope:
            mol_atom_h = atom_h[a_start: a_start + a_size]
            mol_vecs.append(mol_atom_h.sum(dim=0))              # sum pooling
        mol_vecs = torch.stack(mol_vecs, dim=0)                 # (batch, hidden)

        # ---- Step 4: FFN ----
        return self.ffn(mol_vecs)                               # (batch, output_dim)

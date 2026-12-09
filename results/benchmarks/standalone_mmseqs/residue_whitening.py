"""Save and apply a Pfam-fitted transform for normalized ESM-C residue vectors."""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def save_transform(path, mean, projection, *, checkpoint, fit_digest):
    """The columns of projection are ordered by increasing Pfam variance."""
    with Path(path).open("wb") as out:
        np.savez(out, mean=mean.cpu().numpy(), projection=projection.cpu().numpy(),
                 checkpoint=checkpoint, fit_sha256=fit_digest)


def load_transform(path, *, checkpoint, device):
    with np.load(path, allow_pickle=False) as saved:
        if str(saved["checkpoint"]) != checkpoint:
            raise ValueError(f"Transform fitted for {saved['checkpoint']}, requested {checkpoint}")
        return tuple(torch.as_tensor(saved[key], device=device) for key in ("mean", "projection"))


def whiten_residues(unit_residues, mean, projection):
    """Whiten and normalize unit-length residue vectors; exclude specials and padding."""
    return F.normalize((unit_residues.float() - mean) @ projection, dim=-1)

# ProtSent representations

**Protein embedding** is one vector for a whole protein. A downstream predictor can use it as a feature even when it never compares two proteins.

**Residue embedding** is one vector for an amino acid in its sequence context. A protein has one such vector per residue.

**Readout** is the rule that turns embeddings into a prediction or score. A linear probe learns from labeled examples. MaxSim compares two sets of **residue embeddings**.

**Structural group** is a Foldseek cluster in the AFDB training corpus. It can contain several AFDB50 sequence clusters. The two memberships serve different purposes when choosing a positive training pair.

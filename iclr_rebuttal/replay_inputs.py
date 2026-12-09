"""Locations and ordered input identities for the archived ICLR experiments."""

import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = Path(os.environ.get("PROTSENT_ICLR_ARCHIVE", ROOT / "results/iclr_rebuttal")).resolve()
EMBEDDINGS = ARCHIVE / "embeddings"
PROTBENCH = Path(os.environ.get("PROTBENCH_DIR", ROOT.parent / "ProtBench")).resolve()
# ProtBench includes the model path spelling in its embedding cache key.
MODEL_DIR = Path(os.environ.get("PROTSENT_MODEL_DIR", ROOT / "models")).absolute()
DATA = Path(os.environ.get("PROTSENT_DATA_DIR", "/storage/users/ddofer/data")).resolve()

# The saved Pfam exclusion list indexes this exact draw. Embedding rows, labels
# and the saved per-query scores likewise refer to their original split order.
SPLIT_DIGESTS = {
    "pfam_fit": "469fdbfef0b158849d80a6e38fbf75a846f3d163386280508a975fcdcaf23330",
    "scope": "7d06c3eea9c4e0df9d1bae8fab1515d83ddb0bdce9ca689952a62475d6e7d1aa",
    "cath_lookup": "e6770c5560c770e607398ce8146f14b2a1efc4ed79529d21b8e2858c7d3faed7",
    "cath_test": "4ae9ecd4b8850173c2fd75058967f8276117cc821bcdec64f4768a072ecd36a7",
}
LABEL_DIGEST = "6049d95f160272222139c0d8ef889bf85aadd53108202316e95500032ff51075"


def validate_inputs(meta):
    for name, digest in {**SPLIT_DIGESTS, "labels": LABEL_DIGEST}.items():
        values = meta["labels"] if name == "labels" else meta["seqs"][name]
        encoded = json.dumps(values, sort_keys=True, separators=(",", ":")).encode()
        if hashlib.sha256(encoded).hexdigest() != digest:
            raise ValueError(f"{name} differs from the archived ICLR inputs; check the dataset and row order")
    return meta


def read_inputs():
    return validate_inputs(json.loads((EMBEDDINGS / "inputs.json").read_text()))


def pfam_exclusions():
    raw = (EMBEDDINGS / "pfam_fit_exclude.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != "64df1780ac43a44317515d9e676107309b977b30209322995f99a6b14d1b16e6":
        raise ValueError("Pfam exclusions differ from the archived 945 indices")
    return json.loads(raw)["idx"]

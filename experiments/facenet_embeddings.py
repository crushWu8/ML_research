"""Embed every face with a pretrained FaceNet (InceptionResnetV1 trained on VGGFace2).

The crops are the notebook's own: its crop_face / load_* code is executed with the output size
set to 160x160 (FaceNet's input size) instead of 56x64, so the network sees the same face region
(brows to below the chin, no background) and the images come in the same order with the same
labels as in 02_face_recognition.ipynb. The network is used as is: no fine-tuning on these data.

Needs torch and facenet-pytorch (not part of the project's dependencies):
  pip install torch torchvision pillow numpy requests tqdm && pip install --no-deps facenet-pytorch
  (--no-deps: facenet-pytorch pins torch < 2.3; the model code runs on current PyTorch)
  python experiments/facenet_embeddings.py      # -> experiments/results/facenet_embeddings.npz
"""
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from facenet_pytorch import InceptionResnetV1
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments" / "results" / "facenet_embeddings.npz"
WEIGHTS_URL = "https://github.com/timesler/facenet-pytorch/releases/download/v2.2.9/20180402-114759-vggface2.pt"
WEIGHTS = Path(torch.hub.get_dir()) / "checkpoints" / "20180402-114759-vggface2.pt"
WEIGHTS_SHA256 = "281cebca8662831adb987a874bdcb36e73f5b1c6dc5ee5878f305e985625d99b"


def load_model():
    """InceptionResnetV1 with facenet-pytorch's VGGFace2 weights, loaded explicitly.

    The checkpoint predates PyTorch's zip format, which recent PyTorch refuses to read with
    weights_only=True. Before loading it with weights_only=False, its pickle was inspected with
    pickletools (without executing it): it references only collections.OrderedDict,
    torch._utils._rebuild_tensor_v2, torch.FloatStorage and torch.LongStorage, i.e. plain tensors.
    Any other file is refused: its SHA-256 must match the inspected one."""
    if not WEIGHTS.exists():
        WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(WEIGHTS_URL, str(WEIGHTS))
    digest = hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()
    if digest != WEIGHTS_SHA256:
        raise RuntimeError(f"{WEIGHTS} has SHA-256 {digest}, not the inspected {WEIGHTS_SHA256}; not loading it")
    state = torch.load(WEIGHTS, map_location="cpu", weights_only=False)
    state = {k: v for k, v in state.items() if not k.startswith("logits.")}   # VGGFace2 identity classifier
    model = InceptionResnetV1()                     # pretrained=None: build the network, load weights below
    model.load_state_dict(state)                    # strict: every embedding weight must be present
    return model.eval()


def load_faces(size=(160, 160)):
    """Run the notebook's data cell with FACE_SIZE = size; return its namespace."""
    os.chdir(ROOT)
    nb = json.load(open(ROOT / "02_face_recognition.ipynb"))
    src = next("".join(c["source"]) for c in nb["cells"] if "def crop_face" in "".join(c["source"]))
    ns = {"np": np, "Image": Image, "csv": csv, "os": os, "FACE_SIZE": size}
    exec(src, ns)
    return ns


@torch.no_grad()
def embed(X, model, side=160, batch=64):
    out = []
    for i in range(0, len(X), batch):
        x = torch.tensor(X[i:i + batch].reshape(-1, 1, side, side), dtype=torch.float32)
        x = ((x - 127.5) / 128.0).repeat(1, 3, 1, 1)           # FaceNet's input scaling; grey -> RGB
        out.append(model(x).numpy())
    return np.concatenate(out)


def main():
    ns = load_faces()
    model = load_model()
    E_yale = embed(ns["X_yale"], model)
    E_yb = embed(ns["X_yb"], model)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez(OUT, E_yale=E_yale, y_yale=ns["y_yale"], E_yb=E_yb, y_yb=ns["y_yb"])
    print(f"wrote {OUT}: Yale {E_yale.shape}, Extended Yale B {E_yb.shape}")


if __name__ == "__main__":
    main()

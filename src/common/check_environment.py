"""Read-only environment smoke check; no dataset, downloads or training."""
import argparse
import importlib
import importlib.metadata
import platform
import sys

EXPECTED = {
    "torch": ("torch", "2.9.1"),
    "numpy": ("numpy", "2.2.6"),
    "pandas": ("pandas", "2.2.3"),
    "scikit-learn": ("sklearn", "1.7.1"),
    "transformers": ("transformers", "4.57.6"),
    "accelerate": ("accelerate", "1.12.0"),
    "PyYAML": ("yaml", "6.0.3"),
    "matplotlib": ("matplotlib", "3.10.8"),
    "tqdm": ("tqdm", "4.67.1"),
}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    args = parser.parse_args()
    print(f"Python: {platform.python_version()} | {platform.system()} {platform.machine()}")
    print(f"Interpreter: {sys.executable}")
    if sys.version_info[:2] != (3, 11) or sys.maxsize <= 2**32:
        print("[FAIL] Reference runtime requires 64-bit Python 3.11.x.")
        return 1

    failed = False
    for distribution, (module, expected) in EXPECTED.items():
        try:
            actual = importlib.metadata.version(distribution)
            if actual.split("+", 1)[0] != expected:
                raise RuntimeError(f"expected {expected}, found {actual}")
            importlib.import_module(module)
            print(f"[PASS] {distribution} {actual}")
        except Exception as exc:
            failed = True
            print(f"[FAIL] {distribution}: {exc}")
    if failed:
        return 1

    try:
        import torch
        from transformers import DistilBertConfig, DistilBertForSequenceClassification
        cuda = torch.cuda.is_available()
        mps = torch.backends.mps.is_available()
        print(f"CUDA available: {cuda}; build CUDA: {torch.version.cuda}")
        print(f"MPS available: {mps}")
        if cuda:
            print(f"CUDA device: {torch.cuda.get_device_name(0)}")
        if (args.device == "cuda" and not cuda) or (args.device == "mps" and not mps):
            raise RuntimeError(f"Requested device unavailable: {args.device}")
        device = torch.device(args.device)
        if (torch.tensor([1.0, 2.0], device=device) * 2).sum().item() != 6:
            raise RuntimeError("Tensor operation failed")
        config = DistilBertConfig(vocab_size=32, max_position_embeddings=16,
                                  n_layers=1, n_heads=2, dim=16, hidden_dim=32,
                                  num_labels=2)
        model = DistilBertForSequenceClassification(config).to(device).eval()
        ids = torch.tensor([[1, 2, 3, 4]], device=device)
        with torch.no_grad():
            logits = model(input_ids=ids, attention_mask=torch.ones_like(ids)).logits
        if tuple(logits.shape) != (1, 2) or not torch.isfinite(logits).all().item():
            raise RuntimeError("Synthetic DistilBERT smoke check failed")
        print(f"[PASS] Tensor and synthetic DistilBERT forward pass ({device})")
    except Exception as exc:
        print(f"[FAIL] Runtime smoke check: {exc}")
        return 1
    print("Environment check passed.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

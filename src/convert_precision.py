import argparse
from pathlib import Path
import numpy as np


def quantise_int8(vecs):
    scales = np.abs(vecs).max(axis=0) / 127.0
    scales[scales == 0] = 1.0
    q = np.round(vecs / scales).clip(-127, 127).astype(np.int8)
    return q, scales.astype(np.float32)


def dequantise_int8(q, scales):
    return q.astype(np.float32) * scales


def main(input_npz, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data = np.load(input_npz, allow_pickle=True)
    ids, vecs = data["ids"], data["vectors"].astype(np.float32)

    np.savez(out_dir / "features_float64.npz",
             ids=ids, vectors=vecs.astype(np.float64))

    np.savez(out_dir / "features_float32.npz",
             ids=ids, vectors=vecs)

    np.savez(out_dir / "features_float16.npz",
             ids=ids, vectors=vecs.astype(np.float16))

    q, scales = quantise_int8(vecs)
    np.savez(out_dir / "features_int8.npz",
             ids=ids, vectors=q, scales=scales)

    print("\nDisk sizes:")
    for name in ["float64", "float32", "float16", "int8"]:
        path = out_dir / f"features_{name}.npz"
        size_mb = path.stat().st_size / 1e6
        print(f"  {name:8s}: {size_mb:.3f} MB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="outputs/features_words_float32.npz")
    parser.add_argument("--output-dir", default="outputs/precisions")
    args = parser.parse_args()
    main(args.input, args.output_dir)

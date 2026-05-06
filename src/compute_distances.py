import argparse
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform


def cosine_dist_matrix(X):
    return squareform(pdist(X, metric="cosine"))


def load_features(npz_path):
    data = np.load(npz_path, allow_pickle=True)
    ids = data["ids"]
    if "scales" in data.files:
        # int8: dequantise first
        vecs = data["vectors"].astype(np.float32) * data["scales"]
    else:
        vecs = data["vectors"]
    return ids, vecs


def main(table, precisions_dir, out_dir):
    df = pd.read_csv(table).set_index("word_id")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary, all_pairs = [], []

    for prec in ["float64", "float32", "float16", "int8"]:
        path = Path(precisions_dir) / f"features_{prec}.npz"
        ids, vecs = load_features(path)

        if prec == "float64":
            vecs = vecs.astype(np.float64)
        elif prec == "float32":
            vecs = vecs.astype(np.float32)
        elif prec == "float16":
            vecs = vecs.astype(np.float16)

        meta = df.loc[ids]

        t0 = time.perf_counter()
        D = cosine_dist_matrix(vecs.astype(np.float64))
        elapsed = time.perf_counter() - t0

        for word, sub in meta.groupby("word"):
            idx = [list(ids).index(i) for i in sub.index]
            speakers = sub["speaker_id"].values
            for ii in range(len(idx)):
                for jj in range(ii + 1, len(idx)):
                    d = D[idx[ii], idx[jj]]
                    same_spk = speakers[ii] == speakers[jj]
                    all_pairs.append(dict(precision=prec, word=word,
                                          dist=d,
                                          kind="intra" if same_spk else "inter"))

        df_pairs_p = pd.DataFrame([p for p in all_pairs if p["precision"] == prec])
        intra = df_pairs_p[df_pairs_p["kind"] == "intra"]["dist"].mean()
        inter = df_pairs_p[df_pairs_p["kind"] == "inter"]["dist"].mean()
        summary.append(dict(precision=prec,
                            mean_intra=intra,
                            mean_inter=inter,
                            ratio=inter / intra if intra else np.nan,
                            time_seconds=elapsed,
                            n_pairs_intra=len(df_pairs_p[df_pairs_p["kind"] == "intra"]),
                            n_pairs_inter=len(df_pairs_p[df_pairs_p["kind"] == "inter"])))
        print(f"{prec}: intra={intra:.4f}, inter={inter:.4f}, "
              f"ratio={inter/intra:.3f}, time={elapsed:.2f}s")

    pd.DataFrame(summary).to_csv(out_dir / "summary.csv", index=False)
    pd.DataFrame(all_pairs).to_csv(out_dir / "all_pairs.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--table", default="outputs/table_words.csv")
    parser.add_argument("--precisions-dir", default="outputs/precisions")
    parser.add_argument("--output-dir", default="outputs/distances")
    args = parser.parse_args()
    main(args.table, args.precisions_dir, args.output_dir)
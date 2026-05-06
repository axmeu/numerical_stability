"""
Parse the corpus at the WORD level (adapted from parse_corpus.py).
Output a CSV with one row per word occurrence, keeping only words that
have multiple repetitions per speaker AND multiple speakers.
"""
from pathlib import Path
import pandas as pd
import re
import parselmouth
from parselmouth.praat import call
import argparse
from tqdm import tqdm


def save_csv(path, df):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)


def load_metadata(path_dir, filename):
    path = path_dir / filename
    metadata = pd.read_csv(path, sep=";")
    metadata.columns = metadata.columns.str.strip().str.lower().str.replace(" ", "_")
    metadata["spk"] = metadata["spk"].str.strip().str.lower()
    metadata["l1"] = (metadata["l1"].str.strip().str.lower()
                      .map({"fr": "L1", "ru": "L2"}))
    metadata["gender"] = metadata["gender"].str.strip()
    metadata = metadata.set_index("spk")
    return metadata


def map_repetitions(path_dir, filename):
    path = path_dir / filename
    rep = pd.read_csv(path, sep="\t")
    mapping = {}
    occ_cols = [c for c in rep.columns if c.startswith("occ.")]
    for _, row in rep.iterrows():
        word = str(row["Word"]).strip()
        for col in occ_cols:
            rep_idx = int(col.split(".")[1])
            val = row[col]
            corp_num = int(val)
            mapping[corp_num] = (word, rep_idx)
    return mapping  # {corp_num: (word, rep_idx)}


def parse_wav_name(stem):
    stem = stem.strip().lower()
    match = re.search(r"frcorp(\d+)$", stem)
    corp_num = int(match.group(1)) if match else None
    spk = stem.split("_")[0]
    return {"speaker_id": spk, "corp_num": corp_num}


def iter_words(textgrid, word_tier):
    n_intervals = call(textgrid, "Get number of intervals", word_tier)
    for i in range(1, n_intervals + 1):
        label = call(textgrid, "Get label of interval", word_tier, i).strip()
        if not label or label.lower().startswith("ding"):
            continue
        if label.lower() in ("sil", "sp", "<p:>"):
            continue
        onset = call(textgrid, "Get start time of interval", word_tier, i)
        offset = call(textgrid, "Get end time of interval", word_tier, i)
        duration_ms = (offset - onset) * 1000.0
        if duration_ms <= 0:
            continue
        yield label, onset, offset, duration_ms


def parse_file(wav_path, metadata, corpus_index, word_tier):
    info = parse_wav_name(wav_path.stem)
    spk = info["speaker_id"]
    corp_num = info["corp_num"]

    if corp_num is None or corp_num not in corpus_index:
        return []
    if spk not in metadata.index:
        return []

    target_word, rep_idx = corpus_index[corp_num]
    if "distractor" in target_word.lower():
        return []

    spk_meta = metadata.loc[spk]
    textgrid_path = wav_path.with_suffix(".TextGrid")
    if not textgrid_path.exists():
        return []

    textgrid = parselmouth.read(str(textgrid_path))
    rows = []
    speaker_id = spk.upper()

    for label, onset, offset, duration_ms in iter_words(textgrid, word_tier):
        rows.append({
            "speaker_id":  speaker_id,
            "word":        label,
            "target_word": target_word,
            "repetition":  rep_idx,
            "onset_s":     round(onset, 6),
            "offset_s":    round(offset, 6),
            "duration_ms": round(duration_ms, 3),
            "l1_status":   spk_meta["l1"],
            "gender":      spk_meta["gender"],
            "wav_path":    str(wav_path.resolve())
        })
    return rows


def parse_words(raw_dir, metadata_file, corr_file, word_tier,
                min_reps_per_spk, min_spk_per_word, output_path):
    raw_dir = Path(raw_dir)
    tg_dir = raw_dir / "wav_et_textgrids" / "FRcorp_textgrids_only"

    metadata = load_metadata(raw_dir, metadata_file)
    corpus_index = map_repetitions(raw_dir, corr_file)

    wav_files = sorted(tg_dir.rglob("*.wav"))
    all_rows = []
    for wav_path in tqdm(wav_files, desc="Parsing corpus (words)"):
        all_rows.extend(parse_file(wav_path, metadata, corpus_index, word_tier))

    df = pd.DataFrame(all_rows)
    print(f"\nTotal word tokens: {len(df)}, "
          f"unique words: {df['word'].nunique()}, "
          f"speakers: {df['speaker_id'].nunique()}")

    if df.empty:
        raise RuntimeError("No tokens parsed. Check word_tier index.")

    df["word"] = df["word"].str.strip().str.lower()
    df["target_word"] = df["target_word"].str.strip().str.lower()
    df = df[df["word"] == df["target_word"]].drop(columns=["target_word"])

    rep_count = df.groupby(["speaker_id", "word"]).size()
    valid_pairs = rep_count[rep_count >= min_reps_per_spk].index
    df = df.set_index(["speaker_id", "word"]).loc[valid_pairs].reset_index()

    spk_count = df.groupby("word")["speaker_id"].nunique()
    valid_words = spk_count[spk_count >= min_spk_per_word].index
    df = df[df["word"].isin(valid_words)].reset_index(drop=True)

    df = df.sort_values(["speaker_id", "word", "repetition"]).reset_index(drop=True)
    df["repetition_idx"] = df.groupby(["speaker_id", "word"]).cumcount()
    df["word_id"] = (df["speaker_id"] + "_" + df["word"] +
                     "_rep" + df["repetition_idx"].astype(str))

    print("\nAfter filtering:")
    print(f"  tokens:        {len(df)}")
    print(f"  unique words:  {df['word'].nunique()}")
    print(f"  speakers:      {df['speaker_id'].nunique()}")
    print(f"  L1/L2:         {df['l1_status'].value_counts().to_dict()}")
    save_csv(output_path, df)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_dir",          required=True)
    parser.add_argument("--metadata_file",    default="metadata_RUFR.csv")
    parser.add_argument("--corr_file",        default="RUFRcorr.csv")
    parser.add_argument("--word_tier",        type=int, default=1)
    parser.add_argument("--min_reps_per_spk", type=int, default=2)
    parser.add_argument("--min_spk_per_word", type=int, default=2)
    parser.add_argument("--output",           default="outputs/table_words.csv")
    args = parser.parse_args()

    parse_words(raw_dir=args.raw_dir,
                metadata_file=args.metadata_file,
                corr_file=args.corr_file,
                word_tier=args.word_tier,
                min_reps_per_spk=args.min_reps_per_spk,
                min_spk_per_word=args.min_spk_per_word,
                output_path=args.output)
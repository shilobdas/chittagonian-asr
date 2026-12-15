"""
Step 1: build NeMo manifests (one JSON line per audio clip) from the audio folders
and the Excel transcripts.

How audio and text are matched:
  audio file number N  <->  spreadsheet row N  (row 1 is the header, so data index N-2).
  This was verified: audio length and text length correlate at 0.939 with this shift,
  and at about 0.16 with any other shift.

Text cleaning (so every transcript only uses symbols the model's 128-token vocabulary can write):
  - quotes and apostrophes are deleted
  - punctuation becomes a space
  - sentences that contain Bengali digits or the rare letter U+09F1 are dropped

Usage (Colab):
  python training/01_prepare_manifests.py
"""
import argparse
import json
import os
import re
import unicodedata
import wave
import zipfile

import pandas as pd

DIGITS = set("০১২৩৪৫৬৭৮৯")
RARE_LETTER = "ৱ"
SPLITS = ["training", "validation", "test"]


def clean(s: str) -> str:
    s = unicodedata.normalize("NFC", s)
    s = re.sub("[‘’'\"“”]", "", s)
    s = re.sub(r"[।৷,?!\-—–/().:*…]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def main():
    ap = argparse.ArgumentParser()
    base = "/content/drive/MyDrive/chitt_asr"
    ap.add_argument("--excel", default=f"{base}/Chittagonian_translated.xlsx")
    ap.add_argument("--audio-zip", default=f"{base}/Speech.zip")
    ap.add_argument("--audio-root", default="/content/audio/Speech")
    ap.add_argument("--out", default="/content/manifests")
    ap.add_argument("--max-duration", type=float, default=30.0)
    args = ap.parse_args()

    # unpack the audio onto the local disk if it is not there yet
    if not os.path.isdir(args.audio_root):
        print("unzipping", args.audio_zip)
        with zipfile.ZipFile(args.audio_zip) as z:
            z.extractall(os.path.dirname(args.audio_root))

    df = pd.read_excel(args.excel)
    texts = df["Chittagonian Dialect"].astype(str).tolist()
    os.makedirs(args.out, exist_ok=True)

    for split in SPLITS:
        folder = os.path.join(args.audio_root, split)
        kept = []
        dropped = {"digits_or_rare": 0, "empty": 0, "too_long": 0}

        wavs = [f for f in os.listdir(folder) if f.lower().endswith(".wav")]
        for f in sorted(wavs, key=lambda x: int(os.path.splitext(x)[0])):
            num = int(os.path.splitext(f)[0])
            text = clean(texts[num - 2])
            if any(c in DIGITS for c in text) or RARE_LETTER in text:
                dropped["digits_or_rare"] += 1
                continue
            if not text:
                dropped["empty"] += 1
                continue
            with wave.open(os.path.join(folder, f)) as w:
                dur = w.getnframes() / w.getframerate()
            if dur > args.max_duration:
                dropped["too_long"] += 1
                continue
            kept.append({
                "audio_filepath": os.path.join(folder, f).replace("\\", "/"),
                "duration": round(dur, 3),
                "text": text,
            })

        path = os.path.join(args.out, f"{split}.json")
        with open(path, "w", encoding="utf-8") as fh:
            for r in kept:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        hours = sum(r["duration"] for r in kept) / 3600
        print(f"{split}: kept {len(kept)} clips ({hours:.2f} h) | dropped {dropped}")


if __name__ == "__main__":
    main()

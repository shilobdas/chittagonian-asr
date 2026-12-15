"""
Step 4: export a fine-tuned .nemo model to ONNX, and write the token list sherpa-onnx needs.

Run this in Colab (it needs NeMo). Afterwards, on your laptop, run add_metadata.py
(in the project root) to add the settings sherpa-onnx reads from inside the model file.

Usage (Colab):
  python training/04_export_onnx.py --nemo /content/drive/MyDrive/chitt_asr/checkpoints/chitt_ft_2epochs.nemo
"""
import argparse
import os

import nemo.collections.asr as nemo_asr


def main():
    base = "/content/drive/MyDrive/chitt_asr"
    ap = argparse.ArgumentParser()
    ap.add_argument("--nemo", default=f"{base}/checkpoints/chitt_ft_2epochs.nemo")
    ap.add_argument("--out-dir", default=f"{base}/onnx")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    model = nemo_asr.models.EncDecCTCModelBPE.restore_from(args.nemo).eval()

    model.export(os.path.join(args.out_dir, "model.onnx"))

    # tokens.txt: one "symbol id" per line, with the CTC blank as the last id
    with open(os.path.join(args.out_dir, "tokens.txt"), "w", encoding="utf-8") as f:
        for i, s in enumerate(model.decoder.vocabulary):
            f.write(f"{s} {i}\n")
        f.write(f"<blk> {i + 1}\n")

    print("vocab size:", len(model.decoder.vocabulary), "| files:", os.listdir(args.out_dir))


if __name__ == "__main__":
    main()

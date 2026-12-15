"""
Step 2 (and after training): measure word error rate (WER) and character error rate (CER)
of a model on a manifest.

Examples (Colab):
  # baseline: the original model on the validation set
  python training/02_evaluate.py --manifest /content/manifests/validation.json

  # a fine-tuned model saved as a .nemo file, on the test set
  python training/02_evaluate.py --manifest /content/manifests/test.json \
      --nemo /content/drive/MyDrive/chitt_asr/checkpoints/chitt_ft_2epochs.nemo

  # a weights-only checkpoint (.ckpt) on top of the original model
  python training/02_evaluate.py --manifest /content/manifests/test.json \
      --ckpt /content/drive/MyDrive/chitt_asr/checkpoints/best_2epochs.ckpt
"""
import argparse
import json

import torch
import nemo.collections.asr as nemo_asr

BASE_NEMO = "/content/drive/MyDrive/chitt_asr/bangla-stt-conformer-120m-dialects.nemo"


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--base-nemo", default=BASE_NEMO)
    ap.add_argument("--nemo", default=None, help="full fine-tuned .nemo file (used instead of the base model)")
    ap.add_argument("--ckpt", default=None, help="weights-only .ckpt to load on top of the base model")
    ap.add_argument("--show", type=int, default=5, help="how many example clips to print")
    args = ap.parse_args()

    model = nemo_asr.models.ASRModel.restore_from(args.nemo or args.base_nemo)
    if args.ckpt:
        state = torch.load(args.ckpt, map_location="cpu", weights_only=False)["state_dict"]
        model.load_state_dict(state)
    model = model.eval().to("cuda" if torch.cuda.is_available() else "cpu")

    rows = [json.loads(line) for line in open(args.manifest, encoding="utf-8")]
    files = [r["audio_filepath"] for r in rows]
    refs = [r["text"] for r in rows]

    out = model.transcribe(files, batch_size=16)
    if isinstance(out, tuple):
        out = out[0]
    hyps = [h.text if hasattr(h, "text") else h for h in out]

    wer = sum(edit_distance(r.split(), h.split()) for r, h in zip(refs, hyps)) / sum(len(r.split()) for r in refs)
    cer = sum(edit_distance(list(r), list(h)) for r, h in zip(refs, hyps)) / sum(len(r) for r in refs)
    print(f"\n{len(refs)} clips | WER = {wer:.1%} | CER = {cer:.1%}\n")

    for r, h in list(zip(refs, hyps))[: args.show]:
        print("REF:", r)
        print("HYP:", h)
        print()


if __name__ == "__main__":
    main()

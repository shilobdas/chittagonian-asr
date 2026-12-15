# Chittagonian Speech-to-Text (experimental)

A Bangla speech-to-text model fine-tuned for the Chittagonian dialect, packaged to run on a normal laptop CPU with sherpa-onnx. No GPU, NeMo or Colab needed.

**Status: experimental. Not for unsupervised medical or clinical use.** About 1 word in 3 is still wrong. A person must review the output.

## What is in this package

| File | What it is |
|---|---|
| `model.meta.onnx` | The fine-tuned model (about 480 MB). **This is the model file.** |
| `tokens.txt` | The model's token list. Must stay in the same folder as the model. |
| `transcribe.py` | Script that transcribes audio files. |
| `LICENSE` | Apache-2.0 licence text of the base model. |

## How to run it

1. Install Python 3.11 or newer.
2. Put all files in one folder, open a terminal there, and run:

```
python -m venv venv
venv\Scripts\activate
pip install sherpa-onnx soundfile numpy
```

3. Transcribe a recording (a `.wav` file works best):

```
python transcribe.py your_audio.wav
```

You can list several files after the script name. The output is plain text with no punctuation. This is expected, because the model was trained on text without punctuation.

Tips for better results:
- Use short clips (about 3 to 10 seconds). Most training clips were 2 to 10 seconds, and longer recordings are likely less accurate.
- Use clear audio with little background noise.

## How it was made

- **Base model:** `kazalbrur/bangla-asr-conformer-120m-dialects` (Hugging Face), a 120M-parameter NeMo Conformer-CTC model, Apache-2.0 licence.
- **Fine-tuning data:** one Chittagonian speech dataset ([source: fill in]), about 8.4 hours of short clips, split 80/10/10. After cleaning, 6.77 hours were used for training, 0.84 hours for validation and 0.83 hours for testing.
- **Text cleaning:** punctuation removed. Sentences containing digits and one containing a rare letter were dropped, so every transcript uses only symbols the model can write.
- **Training:** about 2 of 5 planned epochs on a Colab T4 GPU. The front end and the lower half of the encoder were frozen (57M of 121M parameters trained). AdamW, learning rate 5e-5, mixed precision.
- **Export:** NeMo to ONNX, with the metadata sherpa-onnx needs added.

## Results

Measured on 776 held-out test clips that were never used for training or model selection:

| | Word error rate | Character error rate |
|---|---|---|
| Original model | 64.0% | 24.4% |
| This model | 37.7% | 11.3% |

Speed: one 20-second recording decoded in 6.8 seconds on a laptop CPU (4 threads). This is a single measurement.

## Known limitations

- Interim result: training stopped at about 2 of 5 planned epochs.
- Only one dataset was used. The test clips come from the same source as the training clips, so results on new speakers, phone microphones or noisy rooms may be worse.
- Chittagonian has no standard spelling, so part of the remaining error is spelling variation.
- The training text is mostly general sentences, so medical vocabulary is probably weaker.
- Ability to understand standard Bangla after fine-tuning has not been measured.

## Licence

The base model is released under Apache-2.0. This model is a fine-tuned modification of it and is shared under the same licence. Changes: fine-tuned on Chittagonian speech and converted to ONNX. Please check that the terms of the fine-tuning dataset also allow sharing.

Fine-tuned by: [Shilob Das], [12/15/2026].

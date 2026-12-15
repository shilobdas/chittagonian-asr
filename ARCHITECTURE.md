# Model architecture and training, in plain words

## The one-line version

The model listens to audio and writes text. It is a **Conformer encoder with a CTC output layer** (NeMo `EncDecCTCModelBPE`, about 121 million parameters). We started from a Bangla model and **fine-tuned** it on Chittagonian speech.

## How audio becomes text

```
audio (16 kHz)
   |
   v
80-band mel features        -> a picture of the sound over time (computed, not learned)
   |
   v
subsampling (4x shorter)    -> fewer time steps, so the next layers are cheaper
   |
   v
18 Conformer blocks         -> the part that "understands" the sound (about 121M parameters)
   |
   v
output layer (CTC)          -> for each time step, a probability over 129 symbols
   |
   v
greedy CTC decoding         -> pick the best symbol per step, merge repeats, drop blanks
   |
   v
text
```

### The parts

- **Mel features.** The sound is cut into short frames and turned into 80 numbers per frame (how much energy is in each frequency band). The settings are in the model file and are normalised per feature.
- **Subsampling.** A small convolution layer makes the sequence 4 times shorter.
- **Conformer blocks (18 of them).** Each block combines two ideas: *self-attention* (every moment can look at every other moment, so the model sees the whole sentence) and *convolution* (it picks up local sound patterns). A block is roughly: feed-forward, attention, convolution, feed-forward. Stacking 18 of them is what gives the model its ability to recognise speech.
- **Output layer and CTC.** The output layer gives, for each time step, a score for each of **129 symbols**: 128 text pieces plus a "blank". CTC is the training rule that lets the model learn without knowing which frame belongs to which letter. At run time, repeated symbols are merged and blanks are removed to get the text.
- **Tokenizer.** The 128 text pieces come from a SentencePiece (BPE) vocabulary, mostly single Bangla letters. This is why the transcripts had to be cleaned: punctuation and digits are not in the vocabulary, so the model cannot write them.

The sizes above come from the training logs (121M encoder parameters, 18 layers, 66.2K parameters in the output layer, 128 tokens, 4x subsampling). The output layer size works out as 512 x 129 + 129, which means the encoder width is 512. For the full list of settings, print the model's own config:

```python
from omegaconf import OmegaConf
print(OmegaConf.to_yaml(model.cfg.encoder))
```

## What we changed in fine-tuning

| | |
|---|---|
| Starting point | `kazalbrur/bangla-asr-conformer-120m-dialects` (Bhatiyali), Apache-2.0 |
| Data | one Chittagonian dataset, 6.77 h train / 0.84 h validation / 0.83 h test after cleaning |
| Frozen | the subsampling front end and the first 9 of 18 Conformer blocks |
| Trained | the upper 9 blocks and the output layer (57.0M of 121M parameters) |
| Why freeze | the lower layers hold the general ability to hear speech; freezing them protects it, and reduces forgetting |
| Optimiser | AdamW, learning rate 5e-5, cosine schedule, 100 warm-up steps |
| Batch | 16, with gradient accumulation 2 (effective batch 32) |
| Precision | mixed (fp16) on a Colab T4 GPU |
| Result (test set, 776 clips) | word error 64.0% -> 37.7%, character error 24.4% -> 11.3% |

Training stopped at about 2 of 5 planned epochs, so this is an interim result.

## From training to running on a laptop

1. **Train** in NeMo on a GPU. Result: a `.nemo` file (the full model, for further training).
2. **Export** to ONNX (`training/04_export_onnx.py`). Same weights, in a portable format.
3. **Add metadata** (`add_metadata.py`) so sherpa-onnx knows the vocabulary size and feature settings.
4. **Run** with sherpa-onnx on a CPU (`transcribe.py`). No NeMo or GPU needed.

## Files in `training/`

| File | Purpose |
|---|---|
| `01_prepare_manifests.py` | match audio to transcripts, clean the text, write the training lists |
| `02_evaluate.py` | measure word and character error rate for any model |
| `03_finetune.py` | the fine-tuning run |
| `04_export_onnx.py` | export to ONNX and write `tokens.txt` |

Run the scripts in order, as separate processes (`python training/01_prepare_manifests.py`, and so on), in a Colab session with a GPU. NeMo must be installed first (`pip install "nemo_toolkit[asr]"`, then restart the session once).

## Known limits

- Only one dataset was used, and the test set comes from the same source.
- Chittagonian has no standard spelling, so part of the remaining error is spelling variation.
- Ability to understand standard Bangla after fine-tuning has not been measured.
- Not for unsupervised medical or clinical use.

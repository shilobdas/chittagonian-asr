"""
Step 3: fine-tune the Bhatiyali Conformer-CTC model on the Chittagonian manifests.

Settings used for the 2-epoch result (WER 64.0% -> 37.7% on the test set):
  - freeze the subsampling front end and the first half of the encoder layers
    (57M of 121M parameters are trained)
  - AdamW, learning rate 5e-5, cosine schedule with 100 warm-up steps
  - batch size 16, gradient accumulation 2 (effective batch 32), mixed precision (fp16)
  - the best checkpoint on validation WER is saved (weights only), then exported to a .nemo file

Always run this as a script in a fresh process (not inside a notebook that has already
loaded a model), so no old state is carried over:

  # quick 20-batch test that everything is set up correctly
  python training/03_finetune.py --smoke

  # the real run
  python training/03_finetune.py --epochs 5
"""
import argparse
import os

import torch
import lightning.pytorch as pl
from lightning.pytorch.callbacks import ModelCheckpoint
from omegaconf import OmegaConf
import nemo.collections.asr as nemo_asr


def make_ds(path, batch_size, shuffle):
    return {
        "manifest_filepath": path,
        "sample_rate": 16000,
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": 2,
        "pin_memory": True,
        "max_duration": 20.0,
        "min_duration": 0.1,
        "trim_silence": False,
        "use_start_end_token": True,
    }


def main():
    base = "/content/drive/MyDrive/chitt_asr"
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-nemo", default=f"{base}/bangla-stt-conformer-120m-dialects.nemo")
    ap.add_argument("--train", default="/content/manifests/training.json")
    ap.add_argument("--val", default="/content/manifests/validation.json")
    ap.add_argument("--out-dir", default=f"{base}/checkpoints")
    ap.add_argument("--out-name", default="chitt_ft_v1.nemo")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--batch-size", type=int, default=16, help="use 8 if the GPU runs out of memory")
    ap.add_argument("--smoke", action="store_true", help="quick 20-batch test, nothing is saved")
    args = ap.parse_args()

    model = nemo_asr.models.ASRModel.restore_from(args.base_nemo)

    # freeze the front end and the first half of the encoder: they keep the general
    # ability to hear speech; the upper half and the output layer learn the dialect
    layers = model.encoder.layers
    for p in model.encoder.pre_encode.parameters():
        p.requires_grad = False
    for layer in layers[: len(layers) // 2]:
        for p in layer.parameters():
            p.requires_grad = False
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"encoder layers: {len(layers)} | trainable params: {trainable / 1e6:.1f}M")

    ckpt_cb = ModelCheckpoint(
        dirpath=args.out_dir, filename="best", monitor="val_wer",
        mode="min", save_top_k=1, save_weights_only=True,
    )

    trainer = pl.Trainer(
        devices=1, accelerator="gpu", precision="16-mixed",
        max_epochs=1 if args.smoke else args.epochs,
        accumulate_grad_batches=2, gradient_clip_val=1.0,
        limit_train_batches=20 if args.smoke else 1.0,
        limit_val_batches=5 if args.smoke else 1.0,
        num_sanity_val_steps=0, log_every_n_steps=10,
        logger=False, enable_checkpointing=not args.smoke,
        callbacks=[] if args.smoke else [ckpt_cb],
    )

    model.set_trainer(trainer)
    model.setup_training_data(make_ds(args.train, args.batch_size, True))
    model.setup_validation_data(make_ds(args.val, args.batch_size, False))
    model.setup_optimization(OmegaConf.create({
        "name": "adamw", "lr": args.lr, "betas": [0.9, 0.98], "weight_decay": 1e-3,
        "sched": {"name": "CosineAnnealing", "warmup_steps": 100, "min_lr": 1e-6},
    }))

    trainer.fit(model)

    if not args.smoke and ckpt_cb.best_model_path:
        state = torch.load(ckpt_cb.best_model_path, map_location="cpu", weights_only=False)["state_dict"]
        model.load_state_dict(state)
        out_path = os.path.join(args.out_dir, args.out_name)
        model.save_to(out_path)
        print("saved:", out_path)


if __name__ == "__main__":
    main()

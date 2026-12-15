import onnx

MODEL  = "model.onnx"
TOKENS = "tokens.txt"

with open(TOKENS, encoding="utf-8") as f:
    vocab_size = sum(1 for line in f if line.strip())

m = onnx.load(MODEL)

meta = {
    "vocab_size": str(vocab_size),
    "normalize_type": "per_feature",
    "subsampling_factor": "4",
    "model_type": "EncDecCTCModelBPE",
    "version": "1",
    "comment": "Chittagonian fine-tune (2 epochs) of Bhatiyali model, exported for sherpa-onnx",
}

del m.metadata_props[:]
for k, v in meta.items():
    p = m.metadata_props.add()
    p.key = k
    p.value = v

print("vocab_size from tokens.txt:", vocab_size)
print("model output shape:", [d.dim_value or d.dim_param for d in m.graph.output[0].type.tensor_type.shape.dim])

onnx.save(m, "model.meta.onnx")
print("saved model.meta.onnx")
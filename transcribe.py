import sys, time
import numpy as np
import soundfile as sf
import sherpa_onnx

recognizer = sherpa_onnx.OfflineRecognizer.from_nemo_ctc(
    model="model.meta.onnx",
    tokens="tokens.txt",
    num_threads=4,
)

for path in sys.argv[1:]:
    audio, sr = sf.read(path, dtype="float32")
    if audio.ndim > 1:                 # stereo -> mono
        audio = audio.mean(axis=1)

    t0 = time.time()
    stream = recognizer.create_stream()
    stream.accept_waveform(sr, audio)
    recognizer.decode_stream(stream)
    took = time.time() - t0

    print(f"\n{path}  ({len(audio)/sr:.1f} s audio, decoded in {took:.1f} s)")
    print(stream.result.text)
"""OpenWhispr's single-request MLX worker. Stdout carries exactly one JSON value."""

import contextlib
import io
import json
import sys
import wave


def main():
    directory, language = sys.argv[1:]
    import numpy as np
    from mlx_audio.stt import load

    with wave.open(io.BytesIO(sys.stdin.buffer.read()), "rb") as audio:
        if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) != (1, 2, 16000):
            raise ValueError("Expected mono 16 kHz PCM16 audio")
        waveform = np.frombuffer(audio.readframes(audio.getnframes()), dtype="<i2")
    model = load(directory)
    result = model.generate(waveform.astype(np.float32) / 32768, sample_rate=16000,
                            language=language, transcript_mode="verbatim", word_timestamps=True)
    return {"text": result.text, "segments": result.segments,
            "words": [word for segment in result.segments for word in segment.get("words", [])]}


if __name__ == "__main__":
    try:
        with contextlib.redirect_stdout(sys.stderr):
            result = main()
        print(json.dumps(result, allow_nan=False))
    except ImportError:
        sys.exit("The Cohere MLX Python runtime requires mlx-audio 0.6.10 and its dependencies.")
    except Exception as exc:
        sys.exit(f"Cohere MLX worker failed: {exc}")

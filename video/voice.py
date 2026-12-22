"""Speak script.json with Kokoro and note when every word is said.

    HF_HUB_OFFLINE=1 <a Python that has kokoro> video/voice.py OUT_FOLDER

Writes OUT/voice.wav and OUT/timing.json (start and end of each line, and of each word in it).
"""
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from kokoro import KPipeline

RATE = 24000
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
script = json.loads((Path(__file__).parent / "script.json").read_text())
pipe = KPipeline(lang_code=script["voice"][0], repo_id="hexgrad/Kokoro-82M")
sound, now, lines = [np.zeros(int(0.2 * RATE), np.float32)], 0.2, []
for line in script["lines"]:
    start, words = now, []
    for part in pipe(line.get("speak", line["say"]), voice=script["voice"], speed=script["speed"]):
        audio = np.asarray(part.audio, np.float32)
        for token in part.tokens or []:
            if token.start_ts is not None and any(c.isalnum() for c in token.text):
                words.append([token.text, round(now + token.start_ts, 3), round(now + token.end_ts, 3)])
        sound.append(audio)
        now += len(audio) / RATE
    lines.append({"id": line["id"], "say": line["say"], "start": round(start, 3), "end": round(now, 3), "words": words})
    sound.append(np.zeros(int(line["gap"] * RATE), np.float32))
    now += int(line["gap"] * RATE) / RATE
sf.write(out / "voice.wav", np.concatenate(sound), RATE)
(out / "timing.json").write_text(json.dumps({"seconds": round(now, 3), "lines": lines}, indent=1))
print(f"{now:.1f} s")
for l in lines:
    print(f"{l['start']:6.2f} to {l['end']:6.2f}  {l['id']:<6} {len(l['words'])} words timed | " + " ".join(w[0] for w in l["words"]))

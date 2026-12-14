"""build_audio.py: the voiceover, one clip per scene, with character timings for the subtitles.
Reads voiceover.json; writes audio/scene_XX.mp3 + audio/timings.json. Bluey, 14 Dec 2026.
Usage: python3 build_audio.py [scene numbers...]   (no numbers = all scenes)"""
import base64, json, subprocess, sys
from pathlib import Path
from eleven import client

HERE = Path(__file__).parent
VO = json.load(open(HERE / "voiceover.json"))
OUT = HERE / "audio"; OUT.mkdir(exist_ok=True)
TJ = OUT / "timings.json"
timings = json.load(open(TJ)) if TJ.exists() else {}
keys = sorted(VO["lines"], key=int)
want = sys.argv[1:] or keys

for i, k in enumerate(keys):
    if k not in want:
        continue
    text = VO["lines"][k]
    r = client.text_to_speech.convert_with_timestamps(
        text=text, voice_id=VO["voice_id"], model_id=VO["model"],
        previous_text=VO["lines"][keys[i - 1]] if i else None,
        next_text=VO["lines"][keys[i + 1]] if i + 1 < len(keys) else None,
        output_format="mp3_44100_128")
    mp3 = OUT / f"scene_{int(k):02d}.mp3"
    mp3.write_bytes(base64.b64decode(r.audio_base_64))
    al = r.normalized_alignment or r.alignment
    dur = float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(mp3)]))
    timings[k] = {"text": text, "dur": dur, "chars": al.characters,
                  "start": al.character_start_times_seconds, "end": al.character_end_times_seconds}
    print(k, f"{dur:.1f}s", flush=True)

json.dump(timings, open(TJ, "w"), ensure_ascii=False)
print("total", round(sum(v["dur"] for v in timings.values()), 1), "s")

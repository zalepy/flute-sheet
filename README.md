# flute-sheet

Extracts the flute part and the piano accompaniment from a flute + piano recording and engraves them as sheet music.
Tuned for one piece so far: "Sitno horo" (Pancho Vladigerov). The output is a draft: on that piece a strict
check confirmed 63% of the written flute notes and 81% of the piano notes, and doubtful bars are marked `(?)` for checking by ear.

Recordings and generated scores are not in this repository, because the music is under copyright.

## Setup (Windows, Git Bash, Python 3.10, NVIDIA GPU with 8 GB)

```bash
mkdir -p work out third_party
python -m venv venv
venv/Scripts/python -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu126
venv/Scripts/python -m pip install librosa soundfile matplotlib verovio music21 pretty_midi mir_eval onnxruntime demucs resampy torchcrepe pymupdf einops rotary-embedding-torch soxr
venv/Scripts/python -m pip install --no-deps basic-pitch
venv/Scripts/python -m pip install https://github.com/CPJKU/beat_this/archive/main.zip
```

For the piano part (Transkun, weights included):

```bash
venv/Scripts/python -m pip install --no-deps transkun
venv/Scripts/python -m pip install moduleconf pydub
```

YourMT3+ needs older packages, so it gets its own environment that borrows PyTorch from the first:

```bash
python -m venv venv-ymt3
cygpath -w "$PWD/venv/Lib/site-packages" > venv-ymt3/Lib/site-packages/shared.pth
venv-ymt3/Scripts/python -m pip install numpy==1.26.4 transformers==4.45.1 "lightning>=2.2.1" mido deprecated python-dotenv wandb
GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 https://huggingface.co/spaces/mimbres/YourMT3 third_party/YourMT3
C=amt/logs/2024/mc13_256_g4_all_v7_mt3f_sqr_rms_moe_wf4_n8k2_silu_rope_rp_b36_nops/checkpoints/last.ckpt
curl -L -o "third_party/YourMT3/$C" "https://huggingface.co/spaces/mimbres/YourMT3/resolve/main/$C"
sed -i 's/weights_only=False/weights_only=True/' third_party/YourMT3/model_helper.py   # safe loading
```

ffmpeg and Chrome (for the PDF) are also needed.

## Run

```bash
ffmpeg -ss 4 -to 217 -i recording.mp3 -ar 44100 work/mix.wav   # trim silence and applause
venv/Scripts/python separate.py work/mix.wav work              # Demucs: flute lands in other.wav
venv/Scripts/python analyze.py                                 # CREPE + basic-pitch
venv/Scripts/python beats.py                                   # beats and downbeats
for s in mix:0:1 other:0:1 other:0.7:1 mix:1:1 other:0:0.75 mix:0.5:0.75; do   # stem:offset:speed
  venv-ymt3/Scripts/python ymt3_run.py $s                      # one pass per process (GPU memory)
done
bash build.sh                                                  # decode, lay out, verify, engrave, PDF
venv/Scripts/python check_audio.py                             # left = original, right = transcription
```

### Piano part

Run the steps above up to and including the `ymt3_run.py` loop, then:

```bash
venv/Scripts/python piano_model.py mix noflute piano   # Transkun on the mix, the mix minus flute, and the piano stem
bash build_piano.sh                                    # classify notes, fit to beats, split hands, engrave, PDF
venv/Scripts/python verify_piano.py                    # check against the recording; writes work/check_piano.wav
```

## Files

- `decode2.py` - votes on notes against the beat grid, choosing sixteenths or triplets per beat (`decode.py` has shared helpers)
- `make_layout.py` - decisions for this piece: bars, theme, trills, rests, spelling, tempo marks
- `engrave.py` - MusicXML, MIDI and pages; `verify.py` - checks every note against the recording
- `piano_score.py` - the whole piano score step, including this piece's solo barlines (`BASS`, `solo`) and tempo marks
- `pshow.py`, `trills.py`, `tempo.py`, `plot.py`, `probe.py`, `show.py` - inspection helpers

For another piece, replace the decisions in `make_layout.py`, and `TWIN` and `beats()` in `decode2.py` / `decode.py`.

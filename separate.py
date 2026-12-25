"""Split the recording into stems with Demucs (6-stem model has a piano stem)."""
import sys, torch, soundfile as sf
from demucs.pretrained import get_model
from demucs.apply import apply_model
src, out = sys.argv[1], sys.argv[2]
y, sr = sf.read(src, dtype='float32'); x = torch.tensor(y.T)
m = get_model('htdemucs_6s'); m.eval(); assert sr == m.samplerate
r = x.mean(0); x = (x - r.mean()) / r.std()
with torch.no_grad():
    s = apply_model(m, x[None], device='cuda' if torch.cuda.is_available() else 'cpu', shifts=2, overlap=0.5, segment=7)[0]
s = s * r.std() + r.mean()
for n, w in zip(m.sources, s):
    print(n, float(w.std())); sf.write(f'{out}/{n}.wav', w.T.cpu().numpy(), sr)

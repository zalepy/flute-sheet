"""Pitch track (CREPE), polyphonic notes (basic-pitch) and onsets for the flute stem."""
import numpy as np, librosa, torch, torchcrepe, pathlib, warnings; warnings.filterwarnings('ignore')
fl,_=librosa.load('work/other.wav',sr=16000); hop=80
x=torch.tensor(fl)[None]
f,p=torchcrepe.predict(x,16000,hop,fmin=230,fmax=2000,model='full',batch_size=512,device='cuda',return_periodicity=True,decoder=torchcrepe.decode.viterbi)
np.savez('work/crepe.npz',f=f[0].cpu().numpy(),p=p[0].cpu().numpy(),hop=hop/16000)
import basic_pitch
from basic_pitch.inference import predict
onnx=pathlib.Path(basic_pitch.__file__).parent/'saved_models/icassp_2022/nmp.onnx'
for n in ('other','mix'):
    mo,mid,ev=predict(f'work/{n}.wav',str(onnx),onset_threshold=.4,frame_threshold=.25,minimum_note_length=50,minimum_frequency=240,maximum_frequency=2400)
    ev=sorted([(a,b,q,v) for a,b,q,v,_ in ev]); np.savez(f'work/bp_{n}.npz',ev=np.array(ev),note=mo['note'],onset=mo['onset']); print(n,len(ev))

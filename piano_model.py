"""Transkun piano transcription of a wav; saves notes (onset, offset, midi, velocity)."""
import sys,os,torch,numpy as np,soundfile as sf,librosa,moduleconf,transkun,time
torch.cuda.set_per_process_memory_fraction(.8); torch.set_grad_enabled(False)
d=os.path.join(os.path.dirname(transkun.__file__),'pretrained'); c=moduleconf.parseFromFile(d+'/2.0.conf')
m=c['Model'].module.TransKun(conf=c['Model'].config).to('cuda'); k=torch.load(d+'/2.0.pt',map_location='cuda',weights_only=True)
m.load_state_dict(k.get('best_state_dict',k.get('state_dict')),strict=False); m.eval()
def load(n):
    if n=='noflute': a=sf.read('work/mix.wav',dtype='float32')[0]; b=sf.read('work/other.wav',dtype='float32')[0]; L=min(len(a),len(b)); return a[:L]-b[:L]
    return sf.read(f'work/{n}.wav',dtype='float32')[0]
for n in sys.argv[1:]:
    t=time.time(); y=load(n)
    if n=='noflute': sf.write('work/noflute.wav',y,44100)
    y=y/abs(y).max()*.9; assert m.fs==44100
    N=m.transcribe(torch.from_numpy(np.ascontiguousarray(y)).cuda(),discardSecondHalf=False)
    A=np.array([(q.start,q.end,q.pitch,q.velocity) for q in N if q.pitch>0]); np.save(f'work/tk_{n}.npy',A); print(n,len(A),'range',A[:,2].min(),A[:,2].max(),round(time.time()-t),'s',flush=True)

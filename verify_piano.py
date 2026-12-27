"""Check the written piano notes against the original recording (control: pitch-shifted), and make a check track."""
import pickle,numpy as np,librosa,soundfile as sf
D=pickle.load(open('work/piano.pkl','rb')); B,g=D['B'],D['grid']; W=[]
for h in D['hand']:
    for i in [q for q in h if h[q]]:
        G=3 if g[i]==3 else 4; w=B[i+1]-B[i]
        for k,ps in h[i].items(): W+=[(B[i]+w*k/G,p,w/G) for p in ps]
W.sort(); y,sr=librosa.load('work/mix.wav',sr=22050); LO=24
C=librosa.amplitude_to_db(np.abs(librosa.cqt(y,sr=sr,hop_length=256,fmin=librosa.midi_to_hz(LO),n_bins=84,tuning=librosa.estimate_tuning(y=y,sr=sr))),ref=np.max); fr=sr/256
def ok(t,p,l):
    q=p-LO
    if not 1<=q<83: return None
    c=C[:,int((t-.02)*fr):int((t+max(.12,l))*fr)+1].max(1); return c[q]>=c[q-1] and c[q]>=c[q+1] and c[q]>c.max()-30
for s in (0,-2,-1,1,2,6): v=[x for x in (ok(t,p+s,l) for t,p,l in W) if x is not None]; print('shift',s,len(v),'%.0f%%'%(100*np.mean(v)))
P=D['P']; used=np.array([min([abs(t-q[0]) for t,p,_ in W if p==q[2] and abs(t-q[0])<.2] or [9]) for q in P]); print('timing error of written notes: median %.0f ms, 90th pct %.0f ms'%(1000*np.median(used[used<9]),1000*np.percentile(used[used<9],90)),'| dropped',int((used==9).sum()))
r=44100; a,_=librosa.load('work/mix.wav',sr=r); z=np.zeros(len(a)+r*3); bn=np.append(B,B[-1]+1)
for t,p,l in W:
    n=int(.55*r); x=np.arange(n)/r; f=440*2**((p-69+.11)/12); s=sum(np.sin(2*np.pi*f*k*x)*np.exp(-x*(3+1.5*k))/k**1.4 for k in range(1,6) if f*k<18000)*.12*np.minimum(1,(n-np.arange(n))/800); j=int(t*r); z[j:j+n]+=s
z=z[:len(a)]; sf.write('work/check_piano.wav',np.c_[a/abs(a).max()*.8,z/abs(z).max()*.8],r)

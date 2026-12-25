"""Left ear: original recording. Right ear: the written notes, at the performance's own timing."""
import json,pickle,numpy as np,librosa,soundfile as sf
S,B=pickle.load(open('work/score.pkl','rb')); L=json.load(open('layout.json',encoding='utf8')); fix={int(k):v for k,v in L['fixes'].items()}; tr={int(k):v for k,v in L['trills'].items()}
sr=44100; y,_=librosa.load('work/mix.wav',sr=sr); z=np.zeros(len(y)); ev=[]
for i in range(L['end']):
    b=fix.get(i) or [(x[0],x[1]) for x in S[i]]; w=B[i+1]-B[i]
    if i in tr: b=[(tr[i]+(k%2),True) for k in range(6)]
    for k,(p,n) in enumerate(b):
        a=B[i]+w*k/len(b); e=a+w/len(b)
        if p and (n or not ev or ev[-1][0]!=p): ev.append([p,a,e])
        elif p: ev[-1][2]=e
for p,a,e in ev:
    n=int((e-a)*sr); t=np.arange(n)/sr; f=440*2**((p-69+.11)/12); env=np.minimum(1,np.minimum(t/.008,(t[-1]-t)/.02+1e-3)); s=int(a*sr); w=(np.sin(2*np.pi*f*t)+.35*np.sin(4*np.pi*f*t)+.1*np.sin(6*np.pi*f*t))*env*.25; z[s:s+n]+=w[:len(z)-s]
sf.write('work/check.wav',np.c_[y/abs(y).max()*.8,z],sr)

import numpy as np,librosa
sr=22050;hop=128
y=sum(librosa.load(f'work/{n}.wav',sr=sr)[0] for n in ('other','piano','guitar','drums'))
o=librosa.onset.onset_strength(y=y,sr=sr,hop_length=hop,n_mels=128,fmax=8000,lag=2)
np.save('work/onset.npy',o); fr=sr/hop
print('sec: best 16th-note period (ms) candidates, 60-140ms')
for s in range(0,212,6):
  x=o[int(s*fr):int((s+8)*fr)]; x=x-x.mean(); w=np.hanning(len(x))
  per=np.arange(.075,.2,.0005); F=np.array([abs(np.sum(x*w*np.exp(-2j*np.pi*np.arange(len(x))/fr/p))) for p in per])/np.sum(abs(x)*w)
  i=[k for k in range(1,len(per)-1) if F[k]>F[k-1] and F[k]>=F[k+1]]; i=sorted(i,key=lambda k:-F[k])[:4]
  print(s,[(round(per[k]*1000,1),round(F[k],2)) for k in i])

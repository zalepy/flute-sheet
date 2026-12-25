import numpy as np,librosa,sys,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
a,b,out=float(sys.argv[1]),float(sys.argv[2]),sys.argv[3]; rows=int(sys.argv[4]) if len(sys.argv)>4 else 4
fig,ax=plt.subplots(rows,1,figsize=(26,7.5*rows)); d=(b-a)/rows
y,sr=librosa.load('work/other.wav',sr=22050); lo=57
C=librosa.amplitude_to_db(abs(librosa.cqt(y,sr=sr,hop_length=128,fmin=librosa.midi_to_hz(lo-.333),n_bins=42*3,bins_per_octave=36,filter_scale=.6)),ref=np.max)
z=np.load('work/crepe.npz'); t=np.arange(len(z['f']))*z['hop']; m=librosa.hz_to_midi(z['f']); m[z['p']<.4]=np.nan
ev=np.load('work/bp_other.npz')['ev']
for i,x in enumerate(np.atleast_1d(ax)):
  s,e=a+i*d,a+(i+1)*d; j,k=int(s*sr/128),int(e*sr/128)
  x.imshow(C[:,j:k],origin='lower',aspect='auto',extent=(s,e,lo-.5,lo+41.5),cmap='magma',vmin=-55,vmax=0)
  x.plot(t,m,'c-',lw=1)
  for q in ev:
    if q[1]>s and q[0]<e: x.plot(q[:2],[q[2]]*2,'g-',lw=2,alpha=.8); x.plot(q[0],q[2],'g|',ms=9)
  x.set_yticks(range(lo,lo+42)); x.set_yticklabels([librosa.midi_to_note(n,unicode=False) for n in range(lo,lo+42)],fontsize=7); x.grid(axis='y',alpha=.2); x.set_xlim(s,e); x.set_ylim(lo-.5,lo+41.5); x.set_xticks(np.arange(np.ceil(s*2)/2,e,.5))
plt.tight_layout(); plt.savefig(out,dpi=60)

"""Find trills: a beat where at least 2 detector passes hear quick alternation of two neighbouring notes."""
import numpy as np,glob,librosa
from decode import beats
def find(verbose=False):
    B=beats(); out={}
    for i in range(444):
        votes={}
        for f in glob.glob('work/ymt3_*.npy'):
            N=np.load(f); N=N[(N[:,0]>=B[i]-.03)&(N[:,0]<B[i+1]-.03)&(N[:,2]>=60)&(N[:,2]<100)]
            for p in set(N[:,2]):
                for d in (1,2):
                    a=len(set(N[N[:,2]==p,0].round(2))); b=len(set(N[N[:,2]==p+d,0].round(2)))
                    if min(a,b)>=3 or (min(a,b)>=2 and max(a,b)>=4): votes.setdefault((int(p),d),[]).append(min(a,b))
        if votes:
            k,v=max(votes.items(),key=lambda x:(len(x[1]),sum(x[1])))
            if len(v)>=2 or max(v)>=4: out[i]=(k[0],k[1],len(v),max(v))
    return out
if __name__=='__main__':
    for i,(p,d,n,m) in find().items(): print(f"{i}:{librosa.midi_to_note(p,unicode=False)}+{d} passes{n} max{m}",end=' | ')

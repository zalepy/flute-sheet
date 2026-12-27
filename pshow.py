import numpy as np,glob,sys,librosa,pickle
from decode import beats
B=beats(); a,b=int(sys.argv[1]),int(sys.argv[2])
T={n:np.load(f'work/tk_{n}.npy') for n in ('mix','noflute','piano','other')}
Y=[np.load(f) for f in glob.glob('work/ymt3_*.npy')]; YM=[np.load(f) for f in glob.glob('work/ymt3_mix*.npy')]
nn=lambda p:librosa.midi_to_note(int(p),unicode=False)
def has(N,t,p,d=.06): return bool(((abs(N[:,0]-t)<d)&(N[:,2]==p)).any())
def feats(t,p):
    pi=sum(bool(((abs(N[:,0]-t)<.06)&(N[:,2]==p)&(N[:,3]==0)).any()) for N in YM); fl=sum(bool(((abs(N[:,0]-t)<.06)&(N[:,2]==p)&(N[:,3]!=0)).any()) for N in Y)
    return has(T['noflute'],t,p),has(T['piano'],t,p),pi,fl
if __name__=='__main__':
    M=T['mix'][T['mix'][:,0].argsort()]
    for i in range(a,b):
        w=B[i+1]-B[i]; out=[]
        for q in M[(M[:,0]>=B[i]-.04)&(M[:,0]<B[i+1]-.04)]:
            n,pp,pi,fl=feats(q[0],q[2]); out.append(f"{nn(q[2])}@{(q[0]-B[i])/w*4:.1f}v{int(q[3])}{'N' if n else ''}{'P' if pp else ''}p{pi}f{fl}")
        print(i,f'{w:.2f}',' '.join(out))

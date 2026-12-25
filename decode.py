"""Beat-synchronous melody decoding: one state per 16th slot (rest | pitch, new/held)."""
import numpy as np, librosa
LO,HI=59,99  # B3..Eb7
def beats():
    b=[float(x) for x in np.load('work/beats.npz')['b']]
    b=[x for x in b if not (72.1<x<79.95) and abs(x-104.64)>.02 and abs(x-29.74)>.02]
    b+=[72.5,73.1,73.7,74.36,75.06,75.76,76.38,77.02,77.69,78.42,79.02,79.5,108.85]
    b=sorted(b); out=[b[0]]
    for x in b[1:]:
        if x-out[-1]>.2: out.append(x)
    return np.array(out)
def features():
    sr=22050; y,_=librosa.load('work/other.wav',sr=sr); tun=librosa.estimate_tuning(y=y,sr=sr,bins_per_octave=12)
    C=np.abs(librosa.cqt(y,sr=sr,hop_length=128,fmin=librosa.midi_to_hz(LO),n_bins=HI-LO+1,tuning=tun,filter_scale=.7))
    return tun,C,sr/128
def main():
    tun,C,fr=features(); print('tuning (semitones)',tun)
    B=beats(); slots=[]; 
    for i in range(len(B)-1): slots+=[(B[i]+(B[i+1]-B[i])*k/4) for k in range(4)]
    slots=np.array(slots+[B[-1]]); n=len(slots)-1; P=HI-LO+1
    d=C.max(0); loud=np.percentile(d,95)
    L=np.log1p(30*C/loud)/np.log(31)
    bo=np.load('work/bp_other.npz'); bm=np.load('work/bp_mix.npz'); bf=22050/256
    dur=len(d)/fr; bfr=bo['note'].shape[0]/dur
    z=np.load('work/crepe.npz'); ct=np.arange(len(z['f']))*z['hop']; cm=librosa.hz_to_midi(z['f'])-tun
    E=np.zeros((n,P)); O=np.zeros((n,P)); en=np.zeros(n)
    for i in range(n):
        a,b=slots[i],slots[i+1]; w=b-a
        j,k=int((a+.15*w)*fr),max(int((a+.95*w)*fr),int((a+.15*w)*fr)+2); cur=L[:,j:k].mean(1)
        pre=L[:,max(0,int((a-.5*w)*fr)):max(1,int((a-.05*w)*fr))].mean(1)
        en[i]=C[:,j:k].max(0).mean()/loud
        j2,k2=int((a+.1*w)*bfr),int((a+w)*bfr)+1; s=slice(LO-21,min(HI-20,88)); m=s.stop-s.start
        N=np.zeros(P); N[:m]=bo['note'][j2:k2,s].mean(0)+.3*bm['note'][j2:k2,s].mean(0)
        j3,k3=max(0,int((a-.25*w)*bfr)),int((a+.55*w)*bfr)+1
        Q=np.zeros(P); Q[:m]=bo['onset'][j3:k3,s].max(0)+.3*bm['onset'][j3:k3,s].max(0)
        cr=np.zeros(P); q=(ct>=a+.2*w)&(ct<a+w)&(z['p']>.3)
        for v in cm[q]:
            r=int(round(v))-LO
            if 0<=r<P: cr[r]+=1/max(1,((ct>=a+.2*w)&(ct<a+w)).sum())
        rel=cur-.6*cur.max()
        E[i]=1.2*N+1.3*rel+.8*cr; O[i]=1.3*Q+1.5*np.maximum(0,cur-pre)
        for p in range(P):                       # penalise overtones of a strong lower note
            for h in (12,19,24):
                if p-h>=0 and N[p-h]>.35 and cur[p-h]>.55*cur[p]: E[i,p]-=.35*N[p-h]
    # register: the flute is normally the top line
    E+=np.clip((np.arange(P)+LO-69)*.02,-.35,.15)[None]
    S=2*P+1; ND,HD,R=slice(0,P),slice(P,2*P),2*P
    J=np.abs(np.subtract.outer(np.arange(P),np.arange(P))); T=np.where(J<=4,0,(J-4)*.045)+(J>12)*.3+(J==0)*.12
    D=np.full(S,-1e9); D[R]=0; D[ND]=0; bk=np.zeros((n,S),int)
    for i in range(n):
        any_=np.maximum(D[ND],D[HD]); src=np.where(D[ND]>=D[HD],np.arange(P),np.arange(P)+P)
        M=any_[:,None]-T; g=M.argmax(0); v=M[g,np.arange(P)]; fr_r=D[R]-.15
        new=np.maximum(v,fr_r)+E[i]+O[i]-.45; bk[i,ND]=np.where(v>=fr_r,src[g],R)
        hold=any_+E[i]; bk[i,HD]=src
        r0=max(any_.max()-.3,D[R]); bk[i,R]=R if D[R]>=any_.max()-.3 else src[any_.argmax()]
        rest=r0+(.75 if en[i]<.06 else .2 if en[i]<.12 else -.1)
        D=np.concatenate([new,hold,[rest]])
    st=[D.argmax()]
    for i in range(n-1,0,-1): st.append(bk[i,st[-1]])
    st=np.array(st[::-1]); pit=np.where(st==R,0,st%P+LO); new=(st<P)
    conf=np.array([0 if p==0 else (E+O)[i,p-LO]-np.partition(np.where(np.arange(P)==p-LO,-9,(E+O)[i]),-1)[-1] for i,p in enumerate(pit)])
    np.savez('work/slots.npz',pit=pit,new=new,conf=conf,t=slots,B=B,en=en)
    return pit,new,conf,B
if __name__=='__main__':
    pit,new,conf,B=main(); nn=lambda p:librosa.midi_to_note(int(p),unicode=False).replace('A#','Bb').replace('D#','Eb')
    for i in range(len(B)-1):
        s=[('.' if pit[4*i+k]==0 else nn(pit[4*i+k]) if new[4*i+k] else '-') for k in range(4)]
        print(f'{i}:{B[i]:.2f} '+' '.join(s)+(' ?' if conf[4*i:4*i+4].min()<-.3 else ''),end=' | ' if i%4<3 else '\n')
    print(); 
    A=pit.reshape(-1,4); m=len(A); best=[]
    for lag in range(40,m-20):
        same=(A[:-lag]==A[lag:]).all(1)&(A[:-lag]>0).any(1); r=np.convolve(same,np.ones(24),'valid'); best.append((r.max(),int(r.argmax()),lag))
    print('repeats (matching beats of 24, start, lag):',sorted(best,reverse=True)[:8])

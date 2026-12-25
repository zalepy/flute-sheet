"""Ensemble decoder. Evidence = note onsets from several YourMT3+ passes + basic-pitch + spectrum.
Each beat chooses 4 sixteenths or 3 triplets; Viterbi over the sounding pitch across beats."""
import numpy as np, librosa, glob
from decode import beats, features
# the opening theme returns 258 beats later: pool the evidence of both hearings
TWIN={**{i:i+258 for i in range(14,28)},**{i+258:i for i in range(14,28)}}
LO,HI=59,99; P=HI-LO+1; R=P
def load():
    ev=[]
    for f in sorted(glob.glob('work/ymt3_*.npy')):
        stem=f.split('ymt3_')[1].split('_')[0]; N=np.load(f)
        N=N[(N[:,2]>=LO)&(N[:,2]<=HI)]
        w=np.where(N[:,3]!=0,1.0,.75 if stem=='other' else .2)
        ev.append(np.c_[N[:,0],N[:,2]-LO,w,N[:,1]])
    e=np.load('work/bp_other.npz')['ev']; e=e[(e[:,2]>=LO)&(e[:,2]<=HI)]
    ev.append(np.c_[e[:,0],e[:,2]-LO,.6*np.ones(len(e)),e[:,1]])
    return ev
def run():
    B=beats(); tun,C,fr=features(); d=C.max(0); loud=np.percentile(d,95); L=np.log1p(30*C/loud)/np.log(31)
    ev=load(); K=len(ev); print('detectors',K)
    # systematic latency against the beat grid
    x=np.concatenate([e[:,0] for e in ev[:-1]]); i=np.clip(np.searchsorted(B,x),1,len(B)-1); near=np.where(x-B[i-1]<B[i]-x,x-B[i-1],x-B[i]); off=np.median(near[abs(near)<.05]); print('latency',round(off,3))
    def on(t,sg):
        v=np.zeros(P)
        for e in ev:
            j=np.searchsorted(e[:,0],[t+off-2.2*sg,t+off+2.2*sg]); u=np.zeros(P)
            for r in e[j[0]:j[1]]: q=int(r[1]); u[q]=max(u[q],r[2]*np.exp(-.5*((r[0]-t-off)/sg)**2))
            v+=u
        return v/K
    for q in range(K): ev[q]=ev[q][ev[q][:,0].argsort()]
    def slot(a,b):
        j,k=int((a+.2*(b-a))*fr),max(int(b*fr),int((a+.2*(b-a))*fr)+2); c=L[:,j:k].mean(1); pre=L[:,max(0,int((a-.06)*fr)):max(1,int((a-.01)*fr))].mean(1)
        rel=c-c.max(); reg=np.clip((np.arange(P)+LO-69)*.008,-.12,.08)
        o=on(a,min(.03,.24*(b-a)))
        return 1.9*o+.5*rel+.5*np.clip(c-pre,0,.6)+reg-.22, .5*rel+reg*.5, C[:,j:k].max(0).mean()/loud, o
    J=abs(np.subtract.outer(np.arange(P),np.arange(P))); T=np.where(J<=5,0,(J-5)*.02)+(J>14)*.25+(J==0)*.1
    def step(D,s):
        n_,h_,en,_=s; M=D[:P,None]-T; g=M.argmax(0); v=M[g,np.arange(P)]; rr=D[R]-.05
        new=np.maximum(v,rr)+n_; hold=D[:P]+h_; nd=np.maximum(new,hold); src=np.where(new>=hold,np.where(v>=rr,g,R),np.arange(P)); isn=new>=hold
        best=D[:P].max(); rv=max(D[R],best-.15)+(.35 if en<.05 else .05 if en<.1 else -.35)
        return np.r_[nd,rv],np.r_[src,R if D[R]>=best-.15 else D[:P].argmax()],np.r_[isn,False]
    # state = (rhythm type 0:sixteenths 1:triplets, pitch); changing rhythm type costs a little
    SW=.22; D=[np.zeros(P+1),np.zeros(P+1)-.1]; hist=[]
    for i in range(len(B)-1):
        w=B[i+1]-B[i]; ND=[]; H=[]
        for m,g in enumerate((4,3)):
            frm=D[m]>=D[1-m]-SW; X0=np.where(frm,D[m],D[1-m]-SW); best=None
            for sh in (0,-.04,-.02,.02):
                X=X0.copy(); bk=[]
                for k in range(g):
                    s=slot(B[i]+sh+w*k/g,B[i]+sh+w*(k+1)/g)
                    if i in TWIN:
                        j=TWIN[i]; w2=B[j+1]-B[j]; s2=slot(B[j]+sh+w2*k/g,B[j]+sh+w2*(k+1)/g); s=tuple((x+y)/2 for x,y in zip(s,s2))
                    X,src,isn=step(X,(s[0]+s[1]*(4/g-1),s[1]*4/g,s[2],s[3])); bk.append((src,isn,s[3]))
                X=X-{0:0,-.02:.02,-.04:.06,.02:.08}[sh]
                if best is None: best=X.copy(); ch=[bk]*(P+1)
                else:
                    u=X>best; best=np.where(u,X,best); ch=[bk if u[q] else ch[q] for q in range(P+1)]
            ND.append(best); H.append((ch,frm))
        D=ND; hist.append(H)
    out=[]; m=int(D[1].max()>D[0].max()); st=int(D[m].argmax())
    for H in hist[::-1]:
        ch,frm=H[m]; bk=ch[st]; o=[]
        for src,isn,ev_ in bk[::-1]:
            o.append((0 if st==R else st+LO,bool(isn[st]),0. if st==R else float(ev_[st]))); st=int(src[st])
        out.append(o[::-1]); m=m if frm[st] else 1-m
    return out[::-1],B
nn=lambda p:librosa.midi_to_note(int(p),unicode=False).replace('A#','Bb').replace('D#','Eb')
def fmt(b): return ' '.join('.' if p==0 else nn(p) if n else '-' for p,n,_ in b)
if __name__=='__main__':
    import pickle; S,B=run(); pickle.dump((S,B),open('work/score.pkl','wb'))
    for i,b in enumerate(S): print(f'{i}: {fmt(b)}',end=' | ' if i%5<4 else '\n')
    ev=[x[2] for b in S for x in b if x[1]]; print('\nnotes',len(ev),'triplet beats',sum(len(b)==3 for b in S),'mean onset support',np.mean(ev),'weak',np.mean(np.array(ev)<.25))
    ct=lambda b:[p for p,_,_ in b]; best=[]
    for lag in range(40,len(S)-30):
        m=np.array([sum(x==y and x>0 for x,y in zip(ct(S[i]),ct(S[i+lag])))/4*(len(S[i])==len(S[i+lag])) for i in range(len(S)-lag)]); r=np.convolve(m,np.ones(16)/16,'valid'); best.append((round(r.max(),2),int(r.argmax()),lag))
    print('repeats (agreement, start, lag)',sorted(best,reverse=True)[:6])

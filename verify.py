"""Does the original recording contain each written note, at its written time? Control: same notes shifted in pitch."""
import json,pickle,numpy as np,librosa
S,B=pickle.load(open('work/score.pkl','rb')); L=json.load(open('layout.json',encoding='utf8')); fix={int(k):v for k,v in L['fixes'].items()}; tr=set(map(int,L['trills']))
y,sr=librosa.load('work/mix.wav',sr=22050); tun=librosa.estimate_tuning(y=y,sr=sr); LO=52
C=librosa.amplitude_to_db(np.abs(librosa.cqt(y,sr=sr,hop_length=128,fmin=librosa.midi_to_hz(LO),n_bins=50,tuning=tun,filter_scale=.7)),ref=np.max); fr=sr/128
def test(sh):
    r={}
    for i in range(L['end']):
        if i in tr: continue
        b=fix.get(i) or [(x[0],x[1]) for x in S[i]]; g=len(b); w=B[i+1]-B[i]
        for k,(p,n) in enumerate(b):
            if not n or p==0: continue
            a=B[i]-.02+w*k/g; c=C[:,int((a-.01)*fr):int((a+w/g)*fr)].max(1); q=p+sh-LO
            if 1<=q<49: r.setdefault(i,[]).append(c[q]>=c[q-1] and c[q]>=c[q+1] and c[q]>c.max()-18)
    return r
if __name__=='__main__':
    T={s:test(s) for s in (0,-2,-1,1,2,6)}
    for s,r in T.items(): v=[x for q in r.values() for x in q]; print('shift',s,'notes',len(v),'present in recording: %.0f%%'%(100*np.mean(v)))
    pr={}
    for a,z in zip(L['bar_starts'],L['bar_starts'][1:]+[L['end']]):
        v=[x for i in range(a,z) for x in T[0].get(i,[])]; 
        if v: pr[a]=float(np.mean(v))
    json.dump(pr,open('work/verify.json','w')); print('bars with every note confirmed',sum(v==1 for v in pr.values()),'of',len(pr),'| under 70%:',sum(v<.7 for v in pr.values()))

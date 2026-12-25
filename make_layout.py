"""Musical decisions layered over the decoder: bars, repeated theme, trills, rests, spelling, tempo."""
import json,pickle,numpy as np
from decode import beats
S,B=pickle.load(open('work/score.pkl','rb')); END=444
P=dict(C=0,D=2,E=4,F=5,G=7,A=9,B=11)
def n(t):
    out=[]
    for x in t.split():
        if x in '.-': out.append((0 if x=='.' else out[-1][0],x=='.' and False)); continue
        a=P[x[0]]+x.count('#')-(1 if 'b' in x else 0)+12*(int(x[-1])+1); out.append((a,True))
    return out
fix={}
theme={14:'A5 Bb5 C#6 D6',15:'F6 D6 C#6 Bb5',16:'A5 Bb5 C#6 D6',17:'F6 D6 C#6 Bb5',18:'A5 Bb5 C#6 D6',19:'F6 D6 C#6 Bb5',20:'A5 Bb5 C#6 D6',
 21:'C#6 Bb5 A5 G#5',22:'G5 G#5 G5 F#5',23:'Eb6 D6 C#6 Bb5',24:'A5 Bb5 C#6 D6',25:'C#6 Bb5 A5 G#5',26:'G5 G#5 G5 F#5'}
for k,v in theme.items(): fix[k]=n(v); fix[k+258]=n(v)
fix[27]=fix[285]=n('Eb5 C#5 Bb4 A4'); fix[35]=n('A5 - G5 -')
fix.update({6:n('A5 Bb5 C#6 D6'),7:n('F6 D6 C#6 Bb5'),8:n('A5 - - -'),9:n('F6 - - -'),10:n('F6 - - -'),11:n('G#6 - - -'),12:n('G#6 - - -'),13:n('F6 - - -'),303:n('A5 - G5 -'),443:n('D7 - - -')})
fix[10][0]=(fix[10][0][0],False); fix[12][0]=(fix[12][0][0],False)
for a,b in ((75,92),(147,158),(427,434)):
    for i in range(a,b): fix[i]=n('. . . .')
fix[158]=n('. . . Bb4')
db=set(np.round(np.load('work/beats.npz')['d'],2)); isd=[any(abs(x-d)<.02 for d in db) for x in B]
# bars: 2 beats, an occasional 3-beat bar only when the downbeats insist
INF=1e9; c=[INF]*(END+1); c[0]=0; pr=[0]*(END+1)
for i in range(END):
    if c[i]<INF:
        for L,pen in ((2,0),(3,2.5)):
            if i+L<=END and c[i]+pen-isd[i]<c[i+L]: c[i+L]=c[i]+pen-isd[i]; pr[i+L]=i
st=[]; i=END
while i>0: i=pr[i]; st.append(i)
st=st[::-1]; print('bars',len(st),'three-beat bars at beats',[a for a,b in zip(st,st[1:]+[END]) if b-a==3])
weak=[]
for a,b in zip(st,st[1:]+[END]):
    e=[x[2] for i in range(a,b) if i not in fix for x in S[i] if x[1]]
    if e and np.mean(e)<.3: weak.append(a)
import os
if os.path.exists('work/verify.json'):   # also flag bars the recording check could not confirm
    v={int(k):x for k,x in json.load(open('work/verify.json')).items()}; weak=sorted(set(weak)|{a for a in st if v.get(a,1)<.5})
print('flagged bars',len(weak),'of',len(st))
q=lambda a,b:int(round(60/np.median(np.diff(B[a:b]))))
json.dump(dict(title='Ситно хоро (Sitno horo)',composer='Pancho Vladigerov',arranger='machine transcription (draft)',file='Sitno_horo_flute',key=-1,end=END,bar_starts=st,
 trills={**{str(i):81 for i in range(0,6)},**{str(i):81 for i in (32,33,34)},**{str(i):85 for i in (38,39,49,50,51)},'302':81,'318':86,'360':74},trill_new=[0,32,38,49,302,318,360],fixes=fix,
 db_spelling=[[92+32,252]],ab_spelling=[[124,252],[300,444]],weak=weak,
 marks={'0':f'q={q(30,140)}','148':'Slower q=%d'%q(147,155),'158':'q=%d'%q(168,208),str([x for x in st if x>=230][0]):'accel. q=%d'%q(230,240),str([x for x in st if x>=254][0]):'Tempo I q=%d'%q(256,300)}),open('layout.json','w',encoding='utf8'),ensure_ascii=False,indent=0)

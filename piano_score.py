"""Piano part: classify notes (piano vs flute), fit to beats, split hands, write MusicXML + pages + MIDI."""
import numpy as np,glob,json,re,verovio,librosa,pickle
from collections import defaultdict
from decode import beats
# ---------- beats: the tracker ran at half speed in the piano solo, so split those beats
B0=beats(); db=np.load('work/beats.npz')['d']
BASS=[66.0,67.04,67.86,68.67,69.51,70.44,71.51]      # low F that opens each bar of the solo
solo=[(63.16,1),(63.59,0),(64.01,1),(64.44,0),(64.87,1),(65.28,0)]+[x for u,v in zip(BASS,BASS[1:]) for x in ((u,1),((u+v)/2,0))]+[(71.51,1),(72.06,0),(72.59,1),(73.18,0),(73.78,0)]
L0=[(x,bool((abs(db-x)<.02).any())) for x in B0 if not 63.0<x<74.3]+[(x,bool(d)) for x,d in solo]; L0.sort(); B=[x for x,_ in L0]; down=[d for _,d in L0]
B=np.array(B); END=int(np.searchsorted(B,209.72))+1
# ---------- piano or flute?
T={n:np.load(f'work/tk_{n}.npy') for n in ('mix','noflute','piano')}
Y=[(('mix' in f),np.load(f)) for f in glob.glob('work/ymt3_*.npy')]
has=lambda N,t,p:bool(((abs(N[:,0]-t)<.06)&(N[:,2]==p)).any())
FL=np.concatenate([N[N[:,3]!=0] for _,N in Y])
def score(t,p):
    s=1.2*has(T['noflute'],t,p)+.8*has(T['piano'],t,p)+(.9 if p<60 else 0)
    for m,N in Y:
        k=(abs(N[:,0]-t)<.06)&(N[:,2]==p)
        if m: s+=.45*bool((k&(N[:,3]==0)).any())
        s-=.3*bool((k&(N[:,3]!=0)).any()) if p>=60 else 0
    near=FL[(FL[:,0]<t+.05)&(FL[:,1]>t-.02)]            # overtone of a flute note?
    if any(p-h in near[:,2] for h in (12,19,24)): s-=.5
    if p>=84 and not (has(T['noflute'],t,p) and has(T['piano'],t,p)): s-=1      # very high: usually flute overtones
    return s
M=T['mix']; X=T['noflute']; extra=[q for q in X if not has(M,q[0],q[2]) and sum(has(N,q[0],q[2]) for m,N in Y if m)>=1]
C=np.array([(*q[:4],score(q[0],q[2])) for q in list(M)+extra]); P=C[(C[:,4]>=1.15)&(C[:,2]>=21)]; P=P[P[:,0].argsort()]
P=P[P[:,0]<210.3]; print('candidates',len(C),'kept as piano',len(P))
# ---------- fit to the beat grid
near=np.array([t-B[abs(B-t).argmin()] for t in P[:,0]]); lat=np.median(near[abs(near)<.05]); print('latency',round(lat,3))
pos=[]; bybeat=defaultdict(list)
for q in P:
    t=q[0]-lat; i=int(np.clip(np.searchsorted(B,t,'right')-1,0,END-1)); w=B[i+1]-B[i]; f=(t-B[i])/w
    if f>.88: i+=1; f=(t-B[i])/w
    if i<END: bybeat[i].append((f,q))
grid={}; ev=defaultdict(dict)       # ev[beat][slot]={pitch:(end,vel)}
for i,L in bybeat.items():
    f=np.array([x for x,_ in L]); best=None
    in_solo=66<=B[i]+.01 and B[i]<71.5
    for g,c in (((3,0),) if in_solo else ((1,0),(2,.004),(4,.012),(3,.011))):
        d=abs(f*g-np.round(f*g).clip(0,g-1))/g; s=np.mean(np.minimum(d,.2)**2)*2.2+c*.45+(.004 if g==3 and not in_solo and len(set(np.round(f*3).clip(0,2)))<3 else 0)
        if best is None or s<best[0]: best=(s,g)
    g=best[1]; grid[i]=g
    for x,q in L: 
        k=int(np.clip(round(x*g),0,g-1)); o=ev[i].setdefault(k,{}); p=int(q[2]); o[p]=(max(q[1],o.get(p,(0,0))[0]),q[3])
grid4=lambda i:3 if grid.get(i)==3 else 4
# ---------- hands: DP over how many of the lowest notes go to the left hand
on=[(i,k,sorted(ev[i][k])) for i in sorted(ev) for k in sorted(ev[i])]
def hc(ps,base,last,dt):
    if not ps: return 0
    sp=ps[-1]-ps[0]; m=np.mean(ps); return max(0,sp-12)*1.2+max(0,sp-16)*4+max(0,len(ps)-4)*3+abs(m-base)*.06+(abs(m-last)*.12/(1+dt) if last else 0)
S=[(0,None,None,None,None)]; hist=[]
for n,(i,k,ps) in enumerate(on):
    dt=0 if n==0 else (B[i]-B[on[n-1][0]])*1.0; new=[]
    for c in range(len(ps)+1):
        l,r=ps[:c],ps[c:]; b=None
        for j,(s,lm,rm,_,_) in enumerate(S):
            v=s+hc(l,46,lm,dt)+hc(r,70,rm,dt)
            if b is None or v<b[0]: b=(v,np.mean(l) if l else lm,np.mean(r) if r else rm,j,c)
        new.append(b)
    hist.append(new); S=new
j=min(range(len(S)),key=lambda q:S[q][0]); cut=[]
for new in hist[::-1]: cut.append(new[j][4]); j=new[j][3]
cut=cut[::-1]; hand={0:defaultdict(dict),1:defaultdict(dict)}
for (i,k,ps),c in zip(on,cut):
    kk=k*4//grid[i] if grid[i] in(1,2,4) else k
    if ps[c:]: hand[0][i][kk]=ps[c:]
    if ps[:c]: hand[1][i][kk]=ps[:c]
# ---------- bars
D=lambda a,L:2.5*(L==3)-(1 if down[a] else 0); c=[1e9]*(END+4); c[0]=0; pr={}
for i in range(END):
    for L in (2,3):
        if i+L<=END and c[i]+D(i,L)<c[i+L]: c[i+L]=c[i]+D(i,L); pr[i+L]=i
st=[]; i=END
while i>0: i=pr[i]; st.append(i)
st=st[::-1]; bars=[list(range(a,z)) for a,z in zip(st,st[1:]+[END])]
# ---------- spelling: per bar, the stretch of the circle of fifths that fits best
NM=['F','C','G','D','A','E','B']
def spellbar(pcs,prevc):
    best=None
    for cc in np.arange(-4,6.1,.5):
        s=.25*abs(cc-prevc)+.05*abs(cc-1); 
        for pc,w in pcs.items(): f=min((q for q in range(-7,13) if (q*7)%12==pc),key=lambda q:abs(q-cc)); s+=w*(f-cc)**2/12
        if best is None or s<best[0]: best=(s,cc)
    cc=best[1]; return cc,{pc:min((q for q in range(-7,13) if (q*7)%12==pc),key=lambda q:abs(q-cc)) for pc in range(12)}
KEY=-1; keyalt=lambda s:-1 if s=='B' else 0
def sp(p,m):
    q=m[p%12]; s=NM[(q+1)%7]; a=(q+1)//7; o=(p-a)//12-1; return s,a,o
# ---------- MusicXML
DIV=12; TY4={4:('quarter',0),3:('eighth',1),2:('eighth',0),1:('16th',0)}; TY3={3:('quarter',0),2:('quarter',0),1:('eighth',0)}
def slots(h,i):
    """[(pitches|None, start, length)] in this beat for one hand; None = rest, 'hold' continues"""
    g=grid4(i); ks=sorted(hand[h][i]); 
    if not ks: return g,[]
    return g,[(hand[h][i][k],k,(ks[n+1] if n+1<len(ks) else g)-k) for n,k in enumerate(ks)]
def ends(ps,i,k): return np.median([ev[i][kk][p][0] for kk in ev[i] for p in ps if p in ev[i][kk]])
def staff(h,bar,m,alt,state):
    out=[]; items=[]   # (pitches, dur, grid, tie_start, tie_stop, beat)
    for i in bar:
        g,sl=slots(h,i); w=B[i+1]-B[i]
        if not sl:
            if state['ring'] and state['ring'][1]>B[i]+.6*w and i!=bar[0]: items.append([state['ring'][0],g if g==4 else 4,4,False,True,i,0]); items[-2][3]=True
            else: items.append([None,4,4,False,False,i,0]); state['ring']=None
            continue
        if sl[0][1]>0: items.append([None,sl[0][1],g,False,False,i,0]); 
        for ps,k,l in sl:
            e=ends(ps,i,k); 
            if len(sl)==1 and k==0: l=g; g2=4; items.append([ps,4,4,False,False,i,0]) if e>B[i]+.35*w else items.extend([[ps,2,4,False,False,i,0],[None,2,4,False,False,i,2]])
            else: items.append([ps,l,g,False,False,i,k])
            state['ring']=(ps,e)
    if all(x[0] is None for x in items): return f'<note><rest measure="yes"/><duration>{DIV*len(bar)}</duration><voice>{1+4*h}</voice><staff>{h+1}</staff></note>',True
    # beams
    def fl(x): return x[0] is not None and (x[1]<3 and x[2]==4 or x[1]==3 and x[2]==4 or x[1]==1 and x[2]==3)
    def sub(x): return x[2]==4 and x[1]==1
    s=''
    for n,(ps,l,g,ts,te,i,k) in enumerate(items):
        ty,dot=(TY3 if g==3 else TY4)[l]; dur=l*DIV//g; a=n>0 and items[n-1][5]==i and fl(items[n-1]) and fl(items[n]); z=n+1<len(items) and items[n+1][5]==i and fl(items[n+1]) and fl(items[n]); bm=''
        if a or z:
            bm=f'<beam number="1">{"continue" if a and z else "end" if a else "begin"}</beam>'
            if sub(items[n]):
                a2,z2=a and sub(items[n-1]),z and sub(items[n+1]); bm+=f'<beam number="2">{"continue" if a2 and z2 else "end" if a2 else "begin" if z2 else "backward hook" if a else "forward hook"}</beam>'
        first=n==0 or items[n-1][5]!=i; last=n+1==len(items) or items[n+1][5]!=i
        tup=f'<tuplet type="{"start" if first else "stop"}" bracket="no"/>' if g==3 and (first or last) and not(first and last) else ''
        for q,p in enumerate(ps or [None]):
            s+='<note>'+('<chord/>' if q else '')
            if p is None: s+='<rest/>'
            else: S_,A,O=sp(p,m); s+=f'<pitch><step>{S_}</step>'+(f'<alter>{A}</alter>' if A else '')+f'<octave>{O}</octave></pitch>'
            s+=f'<duration>{dur}</duration>'+('<tie type="stop"/>' if te else '')+('<tie type="start"/>' if ts else '')+f'<voice>{1+4*h}</voice><type>{ty}</type>'+'<dot/>'*dot
            if p is not None and not te and alt.get((S_,O),keyalt(S_))!=A: s+=f'<accidental>{ {1:"sharp",-1:"flat",0:"natural",2:"double-sharp",-2:"flat-flat"}[A]}</accidental>'
            if p is not None: alt[(S_,O)]=A
            if g==3: s+='<time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification>'
            s+=f'<staff>{h+1}</staff>'+(bm if not q else '')
            nt=('<tied type="stop"/>' if te else '')+('<tied type="start"/>' if ts else '')+(tup if not q else ''); s+=(f'<notations>{nt}</notations>' if nt else '')+'</note>'
    return s,False
qpm=lambda a,b:int(round(60/np.median(np.diff(B[a:b])))); ix=lambda t:int(np.searchsorted(B,t-.05)); bar_at=lambda b:min(st,key=lambda s:abs(s-b))
marks={0:f'q={qpm(30,140)}',bar_at(ix(74.36)):f'Slower q={qpm(ix(80),ix(102))}',bar_at(ix(118.4)):f'accel. q={qpm(ix(120),ix(125))}',bar_at(ix(131)):f'Tempo I q={qpm(ix(131),ix(160))}'}
conf=[]; body=''; cc=1; tm=2; clef=['G','F']; state=[dict(ring=None),dict(ring=None)]
barp=[[ [p for i in b for k in hand[h][i] for p in hand[h][i][k]] for b in bars] for h in (0,1)]
for n,b in enumerate(bars):
    at=''; L=len(b)
    if n==0: at+=f'<divisions>{DIV}</divisions><key><fifths>{KEY}</fifths></key>'
    if n==0 or L!=tm: at+=f'<time><beats>{L}</beats><beat-type>4</beat-type></time>'; tm=L
    if n==0: at+='<staves>2</staves>'
    for h in (0,1):
        look=[p for w in barp[h][n:n+3] for p in w]; md=np.median(look) if look else None; new=clef[h]
        if md is not None and barp[h][n]: new='G' if md>63 else 'F' if md<55 else clef[h]
        if n==0 or new!=clef[h]: clef[h]=new; at+=f'<clef number="{h+1}"><sign>{new}</sign><line>{2 if new=="G" else 4}</line></clef>'
    pcs=defaultdict(float)
    for w in range(max(0,n-1),min(len(bars),n+2)):
        for h in (0,1):
            for p in barp[h][w]: pcs[p%12]+=1 if w==n else .4
    cc,m=spellbar(pcs,cc) if pcs else (cc,spellbar({0:0},cc)[1])
    s=f'<attributes>{at}</attributes>' if at else ''
    if b[0] in marks:
        w,q=re.match(r'(.*?)\s*q=(\d+)',marks[b[0]]).groups(); s+='<direction placement="above">'+(f'<direction-type><words font-weight="bold">{w}</words></direction-type>' if w else '')+f'<direction-type><metronome><beat-unit>quarter</beat-unit><per-minute>{q}</per-minute></metronome></direction-type><staff>1</staff><sound tempo="{q}"/></direction>'
    sc=[r[4] for r in P if B[b[0]]-.05<=r[0]<B[b[-1]+1]-.05]; v=float(np.mean(np.array(sc)<2.0)) if sc else 0; conf.append(v)
    if v>.45: s+='<direction placement="above"><direction-type><words font-size="8">(?)</words></direction-type><staff>1</staff></direction>'
    r,_=staff(0,b,m,{},state[0]); l,_=staff(1,b,m,{},state[1])
    s+=r+f'<backup><duration>{DIV*L}</duration></backup>'+l+('<barline location="right"><bar-style>light-heavy</bar-style></barline>' if n==len(bars)-1 else ''); body+=f'<measure number="{n+1}">{s}</measure>'
xml=f'''<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 3.1 Partwise//EN" "http://www.musicxml.org/dtds/partwise.dtd">
<score-partwise version="3.1"><work><work-title>Ситно хоро (Sitno horo)</work-title></work><identification><creator type="composer">Pancho Vladigerov</creator></identification><part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list><part id="P1">{body}</part></score-partwise>'''
F='out/Sitno_horo_piano'; open(F+'.musicxml','w',encoding='utf8').write(xml)
pickle.dump(dict(P=P,B=B,st=st,END=END,hand=[dict(h) for h in (hand[0],hand[1])],grid=grid),open('work/piano.pkl','wb'))
print('bars',len(bars),'three-beat',sum(len(b)==3 for b in bars),'flagged',sum(v>.45 for v in conf),'triplet beats',sum(g==3 for g in grid.values()))
import music21 as m21
z=m21.converter.parse(F+'.musicxml'); bad=[(p.id,x.number) for p in z.parts for x in p.getElementsByClass('Measure') if abs(x.duration.quarterLength-x.barDuration.quarterLength)>1e-6]; print('bars that do not add up',bad[:8])
tk=verovio.toolkit(); tk.setOptions(dict(pageWidth=2100,pageHeight=2970,scale=36,pageMarginLeft=110,pageMarginRight=110,pageMarginTop=140,pageMarginBottom=90,mnumInterval=0,footer='none',header='auto',breaks='auto')); tk.loadData(xml); n=tk.getPageCount(); tk.renderToMIDIFile(F+'.mid')
fix=lambda t:t.replace('\u00e2\u20ac\u201c','-').replace('\u00e2\u0080\u0093','-')
open('work/print_piano.html','w',encoding='utf8').write('<!doctype html><meta charset=utf-8><style>@page{size:A4;margin:0}body{margin:0}svg{width:210mm;height:296.5mm;display:block;page-break-after:always}.c,.k{position:absolute;font:11pt Georgia,serif;top:7mm}.c{right:12mm;text-align:right}.k{left:12mm;top:8mm;font-size:9pt;font-style:italic}</style><div class=c>Pancho Vladigerov<br><small>piano part, machine transcription (draft)</small></div><div class=k>(?) = uncertain bar, please check by ear</div>'+''.join(fix(tk.renderToSVG(i)) for i in range(1,n+1))); print('pages',n)

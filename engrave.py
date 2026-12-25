"""Turn the decoded beats into a flute part: MusicXML (editable), PDF-ready SVG pages, MIDI."""
import pickle, re, sys, json
from fractions import Fraction as F
S,B=pickle.load(open('work/score.pkl','rb'))
cfg=json.load(open('layout.json',encoding='utf8')) if len(sys.argv)<2 else json.load(open(sys.argv[1]))
END=cfg['end']; PICK=cfg.get('bar_starts'); TR={int(k):v for k,v in cfg.get('trills',{}).items()}
FIX={int(k):v for k,v in cfg.get('fixes',{}).items()}
NAMES={0:('C',0),1:('C',1),2:('D',0),3:('E',-1),4:('E',0),5:('F',0),6:('F',1),7:('G',0),8:('G',1),9:('A',0),10:('B',-1),11:('B',0)}
def spell(pc,k): return ('D',-1) if pc==1 and spans(k,cfg['db_spelling']) else ('A',-1) if pc==8 and spans(k,cfg['ab_spelling']) else NAMES[pc]
def spans(k,seq): return any(a<=k<b for a,b in seq)
DIV=12
def xml_note(p,dur,beat,tie_s,tie_e,trip,typ,dots,beam,trill,extra,tup,acc):
    s='<note>'
    if p==0: s+='<rest/>'
    else:
        st,al=spell(p%12,beat)
        s+=f'<pitch><step>{st}</step>'+(f'<alter>{al}</alter>' if al else '')+f'<octave>{p//12-1}</octave></pitch>'
    s+=f'<duration>{dur}</duration>'+('<tie type="stop"/>' if tie_e else '')+('<tie type="start"/>' if tie_s else '')+f'<voice>1</voice><type>{typ}</type>'+'<dot/>'*dots
    if p and acc is not None: s+=f'<accidental>{acc}</accidental>'
    if trip: s+='<time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification>'
    for n,b in enumerate(beam,1): s+=f'<beam number="{n}">{b}</beam>'
    nt=('<tied type="stop"/>' if tie_e else '')+('<tied type="start"/>' if tie_s else '')+(f'<tuplet type="{tup}" bracket="no"/>' if tup else '')+('<ornaments><trill-mark/></ornaments>' if trill else '')
    return s+(f'<notations>{nt}</notations>' if nt else '')+'</note>'
# 1. flatten to (pitch,start,dur) per beat, merging holds
beats=[]
for i in range(END):
    b=[(p,n) for p,n,*_ in S[i]]
    if i in FIX: b=FIX[i]
    if i in TR: b=[(TR[i],i in cfg['trill_new'])]
    beats.append(b)
bars=[]; starts=PICK; 
for a,z in zip(starts,starts[1:]+[END]): bars.append(list(range(a,z)))
KEYALT={}; 
def groups(b,prev):
    """[(pitch, slots, starts_new)] for a beat"""
    g=[]
    for p,n in b:
        if g and (p==0 and g[-1][0]==0 or p==g[-1][0] and not n): g[-1][1]+=1
        else: g.append([p,1,bool(n) or p==0])
    return g
T4={4:('quarter',0,0),3:('eighth',1,1),2:('eighth',0,1),1:('16th',0,2)}; T3={3:('quarter',0,0),2:('quarter',0,0),1:('eighth',0,1)}
out=[]; ntime=None; midi=[]
allg=[groups(b,None) for b in beats]
for bi,bar in enumerate(bars):
    at=''; n=len(bar)
    if bi==0: at+=f'<divisions>{DIV}</divisions><key><fifths>{cfg["key"]}</fifths></key>'
    if n!=ntime: at+=f'<time><beats>{n}</beats><beat-type>4</beat-type></time>'; ntime=n
    if bi==0: at+='<clef><sign>G</sign><line>2</line></clef>'
    s=f'<attributes>{at}</attributes>' if at else ''
    for bt,txt in cfg.get('marks',{}).items():
        if int(bt) in bar[:]: 
            m=re.match(r'(.*?)\s*q=(\d+)$',txt); w,q=(m.group(1),m.group(2)) if m else (txt,None)
            s+='<direction placement="above">'+(f'<direction-type><words font-weight="bold">{w}</words></direction-type>' if w else '')+(f'<direction-type><metronome><beat-unit>quarter</beat-unit><per-minute>{q}</per-minute></metronome></direction-type>' if q else '')+(f'<sound tempo="{q}"/>' if q else '')+'</direction>'
    if bar[0] in cfg['weak']: s+='<direction placement="above"><direction-type><words font-size="8">(?)</words></direction-type></direction>'
    if all(len(allg[k])==1 and allg[k][0][0]==0 for k in bar):
        s+=f'<note><rest measure="yes"/><duration>{DIV*n}</duration><voice>1</voice></note>'
    else:
      for k in bar:
        g=allg[k]; tot=sum(x[1] for x in g); trip=tot==3 and len(g)>1; un=DIV//tot if len(g)>1 else DIV
        short=[x[0]!=0 and x[1]<(4 if tot==4 else 2) for x in g]; pos=0
        for j,(p,l,new) in enumerate(g):
            typ,dots,bm=(T3 if trip else T4)[l] if len(g)>1 else ('quarter',0,0)
            nxt=g[j+1] if j+1<len(g) else (allg[k+1][0] if k+1<END else None)
            ts=bool(p and nxt and nxt[0]==p and not nxt[2]); te=bool(p and not new)
            def bs(level):
                ok=lambda q:0<=q<len(g) and short[q] and (T3 if trip else T4)[g[q][1]][2]>=level
                if not ok(j): return None
                a,c=ok(j-1),ok(j+1)
                return 'continue' if a and c else 'end' if a else 'begin' if c else (None if level==1 else ('backward hook' if j and short[j-1] else 'forward hook' if j+1<len(g) and short[j+1] else None))
            beam=[x for x in (bs(q) for q in range(1,bm+1)) if x] if short[j] and len(g)>1 else []
            s+=xml_note(p,l*un if len(g)>1 else DIV,k,ts,te,trip,typ,dots,beam,k in cfg['trill_new'],'', ('start' if j==0 else 'stop' if j==len(g)-1 else None) if trip else None,None)
    s+= '<barline location="right"><bar-style>light-heavy</bar-style></barline>' if bi==len(bars)-1 else ''
    out.append(f'<measure number="{bi+1}">{s}</measure>')
xml=f'''<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 3.1 Partwise//EN" "http://www.musicxml.org/dtds/partwise.dtd">
<score-partwise version="3.1"><work><work-title>{cfg["title"]}</work-title></work><identification><creator type="composer">{cfg["composer"]}</creator><creator type="arranger">{cfg["arranger"]}</creator></identification>
<part-list><score-part id="P1"><part-name>Flute</part-name><score-instrument id="I1"><instrument-name>Flute</instrument-name></score-instrument><midi-instrument id="I1"><midi-channel>1</midi-channel><midi-program>74</midi-program></midi-instrument></score-part></part-list><part id="P1">{"".join(out)}</part></score-partwise>'''
open('out/'+cfg['file']+'.musicxml','w',encoding='utf8').write(xml)
# accidentals: let music21 work out what must be printed, then engrave with Verovio
import music21 as m21, verovio
sc=m21.converter.parse('out/'+cfg['file']+'.musicxml'); 
for prt in sc.parts: prt.makeAccidentals(inPlace=True,overrideStatus=True,cautionaryNotImmediateRepeat=False)
ms=[m for m in sc.parts[0].getElementsByClass('Measure')]; print('bars',len(ms),'bad durations',[m.number for m in ms if abs(m.duration.quarterLength-m.barDuration.quarterLength)>1e-6][:10])
it=iter([n.pitch.accidental for n in sc.parts[0].flatten().notes]); names={1:'sharp',-1:'flat',0:'natural'}
def put(mm):
    a=next(it); t=mm.group(0)
    if a is not None and a.displayStatus: t=re.sub(r'(</type>(?:<dot/>)*)',lambda q:q.group(1)+f'<accidental>{names[int(a.alter)]}</accidental>',t,count=1)
    return t
xml=re.sub(r'<note><pitch>.*?</note>',put,xml); open('out/'+cfg['file']+'.musicxml','w',encoding='utf8').write(xml)
tk=verovio.toolkit(); tk.setOptions({'pageWidth':2100,'pageHeight':2970,'scale':40,'pageMarginLeft':120,'pageMarginRight':120,'pageMarginTop':130,'pageMarginBottom':100,'mnumInterval':0,'adjustPageHeight':False,'footer':'none','header':'auto','breaks':'auto','spacingNonLinear':.6})
tk.loadData(xml); N=tk.getPageCount(); print('pages',N)
for i in range(1,N+1): open(f'out/page{i}.svg','w',encoding='utf8').write(tk.renderToSVG(i))
tk.renderToMIDIFile('out/'+cfg['file']+'.mid')
fixdash=lambda t:t.replace('\u00e2\u20ac\u201c','-').replace('\u00e2\u0080\u0093','-')
CAP=f'<div class=c>{cfg["composer"]}<br><small>{cfg["arranger"]}</small></div><div class=k>(?) = uncertain bar, please check by ear</div>'
html='<!doctype html><meta charset=utf-8><style>@page{size:A4;margin:0}body{margin:0}svg{width:210mm;height:296.5mm;display:block;page-break-after:always}.c,.k{position:absolute;font:11pt Georgia,serif;top:7mm}.c{right:13mm;text-align:right}.k{left:13mm;top:8mm;font-size:9pt;font-style:italic}</style>'+CAP+''.join(fixdash(open(f'out/page{i}.svg',encoding='utf8').read()) for i in range(1,N+1))
open('out/print.html','w',encoding='utf8').write(html)

# energy of candidate pitches per slot in the theme (both hearings averaged)
import numpy as np
from decode import beats,features
B=beats(); t,C,fr=features()
import librosa
for i in range(14,24):
    row=[]
    for k in range(4):
        v=0
        for j in (i,i+258):
            w=B[j+1]-B[j]; a=B[j]-.03+w*k/4; c=C[:,int((a+.03)*fr):int((a+w/4)*fr)].mean(1); p=C[:,int((a-.05)*fr):int((a-.005)*fr)].mean(1); v=v+np.maximum(0,c-p)/C.max()+.3*c/C.max()
        o=v[8:32].argsort()[::-1][:3]+8+59; row.append('/'.join(librosa.midi_to_note(int(x),unicode=False) for x in o))
    print(i,row)

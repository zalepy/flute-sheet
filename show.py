import numpy as np,sys,librosa
from decode import beats
B=beats(); f=sys.argv[1]; N=np.load(f); piano=len(sys.argv)>2 and sys.argv[2]=='all'
nn=lambda p:librosa.midi_to_note(int(p),unicode=False).replace('A#','Bb').replace('D#','Eb').replace('G#','G#')
L=[n for n in N if (n[3]!=0 or piano) and n[2]>58]; L.sort(key=lambda n:n[0])
b0,b1=(int(sys.argv[3]),int(sys.argv[4])) if len(sys.argv)>4 else (0,len(B)-1)
for i in range(b0,b1):
    s=[n for n in L if B[i]-.03<=n[0]<B[i+1]-.03]; w=B[i+1]-B[i]
    print(f'{i}: '+' '.join(f"{nn(n[2])}{'' if n[3] else 'p'}@{(n[0]-B[i])/w*4:.1f}" for n in s),end=' | ' if (i-b0)%3<2 else '\n')

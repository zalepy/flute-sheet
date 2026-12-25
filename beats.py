import numpy as np
from beat_this.inference import File2Beats
b,d=File2Beats(checkpoint_path='final0',device='cuda',dbn=False)('work/mix.wav')
np.savez('work/beats.npz',b=b,d=d); print(len(b),len(d))
db=set(np.round(d,2)); print(' '.join(('|' if round(x,2) in db else '')+f'{x:.2f}' for x in b))

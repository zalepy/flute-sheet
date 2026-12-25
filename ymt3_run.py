"""Run YourMT3+ on several versions of the audio; save notes (onset, offset, midi, program)."""
import os,sys,time,numpy as np,soundfile as sf,torch,librosa
root=os.path.abspath('third_party/YourMT3'); work=os.path.abspath('work')
os.environ['WANDB_MODE']='disabled'; sys.path[:0]=[root,root+'/amt/src']; os.chdir(root)
torch.cuda.set_per_process_memory_fraction(0.8)
import torch.serialization as ts
from model_helper import load_model_checkpoint
from utils.audio import slice_padded_array
from utils.event2note import merge_zipped_note_events_and_ties_to_notes
from utils.note2event import mix_notes
import numpy.core.multiarray as ma
from utils.tokenizer import NoteEventTokenizer
from utils.event_codec import FastCodec
from utils.task_manager import TaskManager
from utils.note_event_dataclasses import Event,EventRange
ts.add_safe_globals([ma._reconstruct,ma.scalar,np.dtype,np.ndarray,NoteEventTokenizer,FastCodec,TaskManager,Event,EventRange]+[type(np.dtype(t)) for t in ('f4','f8','i4','i8','bool')])
a=['mc13_256_g4_all_v7_mt3f_sqr_rms_moe_wf4_n8k2_silu_rope_rp_b36_nops@last.ckpt','-p','2024','-tk','mc13_full_plus_256','-dec','multi-t5','-nl','26','-enc','perceiver-tf','-sqr','1','-ff','moe','-wf','4','-nmoe','8','-kmoe','2','-act','silu','-epe','rope','-rp','1','-ac','spec','-hop','300','-atc','1','-pr','16']
m=load_model_checkpoint(a,device='cpu').to('cuda'); sr=m.audio_cfg['sample_rate']; L=m.audio_cfg['input_frames']; print('sr',sr,'seg',L/sr)
def run(y):
    s=torch.from_numpy(slice_padded_array(y[None],L,L).astype('float32')).cuda().unsqueeze(1)
    with torch.autocast('cuda',dtype=torch.float16): tok,_=m.inference_file(bsz=2,audio_segments=s)
    st=[L*i/sr for i in range(len(s))]; out=[]
    for ch in range(m.task_manager.num_decoding_channels):
        z,_,_=m.task_manager.detokenize_list_batches([t[:,ch,:] for t in tok],st,return_events=True)
        out.append(merge_zipped_note_events_and_ties_to_notes(z)[0])
    return [(n.onset,n.offset,n.pitch,n.program) for n in mix_notes(out) if not n.is_drum]
from collections import Counter
for spec in sys.argv[1:]:
    torch.cuda.empty_cache()
    stem,off,rate=spec.split(':'); off,rate=float(off),float(rate); t=time.time()
    y,_=librosa.load(f'{work}/{stem}.wav',sr=sr)
    if rate!=1: y=librosa.effects.time_stretch(y,rate=rate)
    y=np.concatenate([np.zeros(int(off*sr),'float32'),y]); y=y/abs(y).max()*.9
    N=np.array([((a-off)*rate,(b-off)*rate,p,g) for a,b,p,g in run(y)]); np.save(f'{work}/ymt3_{stem}_{off}_{rate}.npy',N)
    print(spec,len(N),'programs',Counter(N[:,3].astype(int)).most_common(6),round(time.time()-t),'s',flush=True)

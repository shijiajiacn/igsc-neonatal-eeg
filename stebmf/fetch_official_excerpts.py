"""Extract fixed EEG channels and ECG from official EDF byte ranges.

All 79 recording identifiers are included without selecting by artifact or
seizure content. The predeclared window is 600--780 s of the original EDF.
Full EDF MD5 values are repository metadata, not recomputed local digests.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import urllib.request,urllib.error,json,time,threading,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parent
import os
OUT=Path(os.environ.get('CGCS_EXCERPTS',ROOT.parent/'data'/'helsinki_excerpts'));OUT.mkdir(parents=True,exist_ok=True)
META=ROOT/'zenodo_metadata.json'
START=600;DURATION=180
lock=threading.Lock();next_request=0.

def get_range(url,a,b):
 global next_request
 for attempt in range(3):
  with lock:
   wait=max(0,next_request-time.monotonic());next_request=max(next_request,time.monotonic())+.75
  if wait:time.sleep(wait)
  req=urllib.request.Request(url,headers={'Range':f'bytes={a}-{b}','User-Agent':'NeonatalEEGReproducibility/1.0'})
  try:
   with urllib.request.urlopen(req,timeout=45) as f:
    status=f.status;content_range=f.headers.get('Content-Range');data=f.read()
   if status!=206 or len(data)!=b-a+1 or not content_range.startswith(f'bytes {a}-{b}/'):
    raise ValueError(f'Range contract failed {status} {content_range} {len(data)}')
   return data,content_range
  except urllib.error.HTTPError as e:
   if e.code in [429,503] and attempt<2:time.sleep(min(int(e.headers.get('Retry-After','15')),60));continue
   raise
 raise RuntimeError('download retries exceeded')

def decode_header(h):
 ns=int(h[252:256]);o=256;fields={}
 for k,w in [('label',16),('transducer',80),('dimension',8),('pmin',8),('pmax',8),('dmin',8),('dmax',8),('prefilter',80),('spr',8),('reserved',32)]:
  fields[k]=[h[o+j*w:o+(j+1)*w].decode('ascii').strip() for j in range(ns)];o+=w*ns
 fields.update(header_bytes=int(h[184:192]),n_records=int(h[236:244]),record_seconds=float(h[244:252]))
 return fields

def extract(file):
 ident=int(file['key'][3:-4]);path=OUT/f'eeg{ident}_600to780.npz'
 if path.exists():return json.loads((OUT/f'eeg{ident}_provenance.json').read_text())
 url=file['links']['self']
 # Dataset EDFs have 21 channels; retrieve enough bytes to check the header.
 h,hrange=get_range(url,0,5631);d=decode_header(h)
 if d['header_bytes']!=len(h):
  h,hrange=get_range(url,0,d['header_bytes']-1);d=decode_header(h)
 samples=np.array([int(s) for s in d['spr']]);record_samples=int(samples.sum());record_bytes=2*record_samples
 sec=d['record_seconds'];rec0=int(START/sec);rec1=int((START+DURATION)/sec)
 if rec1>d['n_records']:raise ValueError(f'recording {ident} shorter than fixed window')
 a=d['header_bytes']+rec0*record_bytes;b=d['header_bytes']+rec1*record_bytes-1
 data,drange=get_range(url,a,b);digital=np.frombuffer(data,dtype='<i2').reshape(rec1-rec0,record_samples)
 indexes=[]
 for electrode in ['F3','F4','C3','C4']:
  match=[i for i,label in enumerate(d['label']) if label.split()[0].upper()=='EEG' and label.split()[1].split('-')[0].upper()==electrode]
  if len(match)!=1:raise ValueError(f'fixed electrode {electrode} absent or ambiguous')
  indexes.append(match[0])
 ecg=[i for i,label in enumerate(d['label']) if label.upper().startswith('ECG')]
 if len(ecg)!=1:raise ValueError(f'ECG channel absent or ambiguous {ident}')
 indexes+=ecg
 arrays=[];offsets=np.r_[0,np.cumsum(samples)];fs=[samples[i]/sec for i in indexes]
 if set(fs)!={256.}:raise ValueError(f'sample-rate contract {ident}: {fs}')
 for i in indexes:
  x=digital[:,offsets[i]:offsets[i+1]].astype(float).reshape(-1)
  x=(x-float(d['dmin'][i]))*(float(d['pmax'][i])-float(d['pmin'][i]))/(float(d['dmax'][i])-float(d['dmin'][i]))+float(d['pmin'][i])
  if d['dimension'][i].lower() not in ['uv','µv']:raise ValueError(f'unit mismatch {ident}')
  arrays.append(x)
 X=np.column_stack(arrays).astype(np.float32)
 np.savez_compressed(path,X=X,fs=np.array(256.),t_offset_s=np.array(START),eeg_idx=np.arange(4),ecg_idx=np.array([4]),ch_names=np.array([d['label'][i] for i in indexes]))
 provenance=dict(subject=ident,source_dataset_doi='10.5281/zenodo.2547147',source_file=file['key'],source_url=url,
  repository_full_edf_checksum=file.get('checksum'),full_edf_checksum_recomputed=False,
  source_edf_bytes=file['size'],recording_seconds=d['n_records']*sec,offset_seconds=START,duration_seconds=DURATION,
  header_content_range=hrange,data_content_range=drange,header_sha256=hashlib.sha256(h).hexdigest(),
  data_range_sha256=hashlib.sha256(data).hexdigest(),extract_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
  selected_channels=[d['label'][i] for i in indexes],sample_rate=256.,physical_units='uV')
 (OUT/f'eeg{ident}_provenance.json').write_text(json.dumps(provenance,indent=2))
 return provenance

def main():
 (ROOT/'audit').mkdir(exist_ok=True)
 if not META.exists():
  with urllib.request.urlopen('https://zenodo.org/api/records/2547147',timeout=30) as f:meta=json.load(f)
  META.write_text(json.dumps(meta,indent=2))
 else:meta=json.loads(META.read_text())
 files=sorted([f for f in meta['files'] if f['key'].startswith('eeg') and f['key'].endswith('.edf')],key=lambda f:int(f['key'][3:-4]))
 complete=[];errors=[]
 with ThreadPoolExecutor(max_workers=3) as pool:
  jobs={pool.submit(extract,f):f['key'] for f in files}
  for job in as_completed(jobs):
   try:p=job.result();complete.append(p);print('EDF_EXTRACT',p['subject'],len(complete),'/79',flush=True)
   except Exception as e:errors.append(dict(file=jobs[job],error=str(e)));print('EDF_FAILED',jobs[job],repr(e),flush=True)
 (ROOT/'audit/official_extract_provenance.json').write_text(json.dumps(sorted(complete,key=lambda d:d['subject']),indent=2))
 (ROOT/'audit/official_extract_errors.json').write_text(json.dumps(errors,indent=2))
 if errors:raise RuntimeError(f'{len(errors)} downloads need retry; valid files retained')
 print('All 79 fixed-window official EDF extracts saved',flush=True)
if __name__=='__main__':main()

# FINAL MEDICAL PIPELINE V4.5 KAGGLE TRAIN AND SAVE -- full training, resume, statistics and three-cohort XAI
# Python 3.10+, TensorFlow/Keras 3, keras-hub, numpy, pandas, scipy, sklearn,
# opencv-python, Pillow, matplotlib. Kaggle GPU; enable Internet or cache weights.
# Run from a single notebook cell with exec(compile(open(...).read(), ..., 'exec')).
# No test set is used for optimization. Existing V3 external results were seen:
# V4 is a retrospective re-evaluation, NOT a pristine prospective external test.
import os
os.environ.setdefault('KERAS_BACKEND','tensorflow')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
import gc, re, json, hashlib, time, platform, itertools, warnings, shutil, traceback
from pathlib import Path
import numpy as np
import pandas as pd
import cv2
from PIL import Image, ImageOps
from scipy.special import expit, logit
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (roc_auc_score, average_precision_score, confusion_matrix,
    matthews_corrcoef, roc_curve, precision_recall_curve, brier_score_loss)
from sklearn.linear_model import LogisticRegression
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ---------------------------- CONFIGURATION ----------------------------
INPUT = Path('/kaggle/input')
# AUTO trains missing folds and resumes verified completed folds.
# Set True for a separate training run that records accuracy at every epoch,
# without importing earlier checkpoints. Reruns resume within the separate root.
FRESH_TRAINING = False
_default_out = ('/kaggle/working/final_medical_pipeline_v45_fresh_accuracy'
                if FRESH_TRAINING else '/kaggle/working/final_medical_pipeline_v45')
OUT = Path(os.environ.get('FRACTURE_V45_OUT', _default_out))
if FRESH_TRAINING and OUT.resolve() == Path('/kaggle/working/final_medical_pipeline_v45').resolve():
    raise ValueError('Fresh training requires a separate output directory.')
SOURCE_AUDIT = Path(os.environ.get('FRACTURE_SOURCE_AUDIT','/kaggle/working/final_medical_pipeline_v42'))
# Optional adjudication of representative pairs. Only explicit, documented
# different-acquisition decisions remove a screening edge. Uncertain pairs stay linked.
PAIR_REVIEW_CSV = ''  # no manual adjudications in the reviewed V4.5 audit
VERIFY_SOURCE_BYTES = True  # mandatory for this approved fixed protocol
ORIGINAL = INPUT / 'datasets/ukrsah/x-ray-imaging-dataset/X-Ray Imaging Dataset for Detecting Fractured vs./X-ray Imaging Dataset for Detecting Fractured vs. Non-Fractured Bones/X-ray Imaging Dataset for Detecting Fractured vs. Non-Fractured Bones/Original Dataset'
# If auto-discovery finds several candidates it stops, rather than using the wrong source.
MULTIREGION = INPUT / 'datasets/bmadushanirodrigo/fracture-multi-region-x-ray-data/Bone_Fracture_Binary_Classification/Bone_Fracture_Binary_Classification/train'
MURA = INPUT / 'datasets/cjinny/mura-v11/MURA-v1.1/valid'
FRACATLAS = INPUT / 'datasets/ukrsah/fracatlas/FracAtlas/images'
# Optional CSV: path (absolute or unique suffix), patient_id, study_id, anatomy.
# Patient identifiers must be trustworthy; prefix IDs by institution if not globally unique.
METADATA_CSV = None
# Optional radiologist-adjudicated MURA study CSV: study_id (XR_x/patient/study), fracture (0/1).
MURA_FRACTURE_CSV = None
# Optional independently sourced, never-before-evaluated fracture cohort with same class folders.
FRESH_EXTERNAL = None
SEED=42; K=5; BATCH=16; BOOT=2000; PAIR_BOOT=5000
EPOCHS_HEAD=10; EPOCHS_FINE=20; EPOCHS_SCRATCH=30; PATIENCE=6
HEAD_LR=3e-4; CNN_FINE_LR=1e-5; VIT_FINE_LR=1e-5; SCRATCH_LR=3e-4
VIT_PRESET='vit_base_patch16_224_imagenet'
PHASH_THR=6; DHASH_THR=6; HASH_BATCH=48
RUN_ABLATION=True  # two pretrained CNNs, full vs minimal preprocessing, same folds
RUN_OCCLUSION=True; CASES_PER_TYPE=3
RESUME=True  # reuse complete folds only when the code, data and configuration fingerprints match
# Hash matches are screening candidates, not proof of duplication. Exact copies alone
# are deduplicated. Strong visually corroborated candidates are grouped, not deleted.
# Optional manual adjudication CSV: path_a,path_b,decision (same_acquisition/different).
# Decisions must be made from provenance/image review, without model predictions.
REVIEW_CSV=None
AUDIT_ONLY=False  # final training by default, controlled by RUN_APPROVED_TRAINING below
MIN_RETAIN_FRACTION=0.60  # review trigger, not a minimum scientific sample size
# Set only AFTER reviewing exact-copy evidence and class/source/group support.
# The approval is bound to the exact internal/external manifests and split policy.
# User's reviewed V4.5 audit; do not approve a changed cohort automatically.
EXPECTED_SOURCE_SHA256='a1f76454f3b5b947a823270c9a3f938718e9fb3640c2039bd0dd310478eb29fa'
EXPECTED_AUDIT_SHA256='040a47203a74f6798af8041ae1229154222c0e3727fc821b300d1c7c463b38fe'
EXPECTED_SPLIT_SHA256='d44b4fa4b48bd782e9a7cb662f2aa303dcbe80088a9a681672fb50593b08a18f'
APPROVED_AUDIT_SHA256=EXPECTED_AUDIT_SHA256  # exact reviewed hash, not a previous cell's environment variable
# Change to False to require a manual audit before training. This final script is
# intended for the already-reviewed V4.5 cohort only.
RUN_APPROVED_TRAINING=True
# AUTO: verify/reuse existing runs, train only missing folds, finish all reports.
# REPORTS_ONLY: never train; all 40 verified completion markers must exist.
# Set FORCE_REBUILD_REPORTS=True to recalculate core tables from saved probabilities.
# Kaggle Save & Run All: train from scratch if no saved folds exist, otherwise resume.
EXECUTION_MODE=os.environ.get('FRACTURE_EXECUTION_MODE','AUTO').upper()
FORCE_REBUILD_REPORTS=False
FORCE_REBUILD_OCCLUSION=False
INTEGRATED_RELEASE='v45_kaggle_train_save_complexity_20261203'
if EXECUTION_MODE not in {'AUTO','REPORTS_ONLY'}: raise ValueError('Use AUTO or REPORTS_ONLY')
if FRESH_TRAINING and EXECUTION_MODE!='AUTO': raise ValueError('Fresh training requires AUTO mode')
# Optional mounted V4.2 audit root / previous FINAL output for a fresh Kaggle session.
AUDIT_RESTORE_ROOT=os.environ.get('FRACTURE_AUDIT_RESTORE_ROOT','').strip()
RESUME_FROM=os.environ.get('FRACTURE_RESUME_FROM','').strip()
AUTO_REBUILD_AUDIT=True
# Weights-only checkpoints are authoritative, verified and saved for every fold.
# Optional complete Keras model exports require extra disk and are not needed for resume.
EXPORT_FULL_MODELS=os.environ.get('FRACTURE_EXPORT_FULL_MODELS','0')=='1'
RELEASE_ID='v45_final_20261202_r2'
LEGACY_RELEASE_ID='v45_final_20261202_r1'
LEGACY_MODELS={'CNN','ALEXNET','RESNET','INCEPTION'}
if not RUN_APPROVED_TRAINING: AUDIT_ONLY=True
if APPROVED_AUDIT_SHA256!=EXPECTED_AUDIT_SHA256 and not AUDIT_ONLY:
    raise RuntimeError('Training approval differs from the reviewed V4.5 cohort.')
MAX_GROUP_FRACTION=0.10
MAX_BRIDGE_QUARANTINE_FRACTION=0.05  # operational review guard, not a scientific cutoff
ACTIVE_POLICY='uninitialized'
NCC_THR=0.985; MAE_THR=0.045

MODELS=['CNN','ALEXNET','RESNET','INCEPTION','EFFNET','VIT']
IMG_EXT={'.png','.jpg','.jpeg','.bmp','.tif','.tiff'}
DIRS=['audit','splits','checkpoints','predictions','results','figures','logs','cache']
for d in DIRS: (OUT/d).mkdir(parents=True,exist_ok=True)

def csv(df, path):
    path=OUT/path; path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp'); df.to_csv(tmp,index=False); tmp.replace(path)
def js(obj,path):
    p=OUT/path; p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp'); tmp.write_text(json.dumps(obj,indent=2,default=str)); tmp.replace(p)
def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()
def seed_value(*parts):
    return int(hashlib.sha256(str((SEED,*parts)).encode()).hexdigest()[:8],16) % (2**31-1)
def both(df, label='dataset'):
    if set(df.y.unique())!={0,1}: raise RuntimeError(f'{label} must contain both classes')
def class_folders(root):
    if not root.is_dir(): return None
    dirs={p.name.lower().replace('-','').replace('_','').replace(' ',''):p for p in root.iterdir() if p.is_dir()}
    neg=next((dirs[n] for n in ['nonfractured','nonfracture','notfractured','normal'] if n in dirs),None)
    pos=next((dirs[n] for n in ['fractured','fracture'] if n in dirs),None)
    return (neg,pos) if neg and pos else None

def unique_root(candidates, description):
    candidates=sorted(set(Path(x) for x in candidates))
    if len(candidates)!=1: raise RuntimeError(f'Set {description} explicitly; found {candidates}')
    return candidates[0]
def resolve_paths():
    original=Path(ORIGINAL)
    if not class_folders(original):
        original=unique_root([p for p in INPUT.rglob('Original Dataset') if class_folders(p)],'ORIGINAL')
    if MULTIREGION is None:
        candidates=[p/'train' for p in INPUT.rglob('Bone_Fracture_Binary_Classification') if class_folders(p/'train')]
        mr=unique_root(candidates,'MULTIREGION')
    else:
        mr=Path(MULTIREGION); mr=mr/'train' if class_folders(mr/'train') else mr
    if not class_folders(mr): raise RuntimeError(f'Invalid multi-region train directory {mr}')
    mura=Path(MURA)
    if not mura.is_dir():
        mura=unique_root([p for p in INPUT.rglob('valid') if p.is_dir() and any(p.glob('XR_*'))],'MURA')
    frac=Path(FRACATLAS)
    if not class_folders(frac):
        frac=unique_root([p for p in INPUT.rglob('images') if 'fracatlas' in str(p).lower() and class_folders(p)],'FRACATLAS')
    return original,mr,mura,frac

def record(path,y,source,task='fracture',patient='',study='',anatomy='unknown'):
    p=Path(path); return dict(path=str(p),y=int(y),source=source,task=task,patient_id=patient,study_id=study,anatomy=anatomy)
def scan_binary(root,source):
    folders=class_folders(root)
    if not folders: raise RuntimeError(f'Missing binary class folders: {root}')
    return [record(p,y,source) for y,d in enumerate(folders) for p in sorted(d.rglob('*')) if p.is_file() and p.suffix.lower() in IMG_EXT]
def scan_mura(root):
    rows=[]
    for p in sorted(root.glob('XR_*/*/*/*')):
        if p.suffix.lower() not in IMG_EXT: continue
        anatomy,pat,study=p.relative_to(root).parts[:3]
        m=re.search(r'_(positive|negative)$',study,re.I)
        if not m: raise ValueError(f'MURA label not found: {p}')
        rows.append(record(p,m[1].lower()=='positive','mura','abnormality',f'MURA:{pat}',f'{anatomy}/{pat}/{study}',anatomy))
    return rows

def apply_metadata(df):
    if METADATA_CSV is None: return df
    md=pd.read_csv(METADATA_CSV,dtype=str).fillna('')
    if 'path' not in md: raise ValueError('METADATA_CSV requires path')
    for r in md.to_dict('records'):
        idx=df.index[df.path.eq(r['path'])]
        if len(idx)==0: idx=df.index[df.path.str.endswith('/'+r['path'].lstrip('/'))]
        if len(idx)!=1: raise ValueError(f'Metadata path ambiguous/missing: {r["path"]}')
        for col in ['patient_id','study_id','anatomy']:
            if r.get(col): df.loc[idx,col]=r[col]
    return df

# ------------------ READABILITY, HASHES AND DUPLICATE AUDIT ------------------
POP=np.array([i.bit_count() for i in range(256)],np.uint8)
def pack(bits): return np.packbits(bits.reshape(-1)).view(np.uint64)[0]
def hash_image(g):
    a=cv2.resize(g,(32,32),interpolation=cv2.INTER_AREA).astype(np.float32)
    d=cv2.dct(a)[:8,:8]; med=np.median(d.ravel()[1:]); b=d>med; b[0,0]=False
    q=cv2.resize(g,(9,8),interpolation=cv2.INTER_AREA).astype(np.int16)
    return pack(b),pack(q[:,1:]>q[:,:-1])
def orientations(g):
    return [np.ascontiguousarray(np.rot90(a,k)) for a in (g,np.fliplr(g)) for k in range(4)]
def hamming(q,r):
    x=np.bitwise_xor(q[:,None],r[None,:]); return POP[x.view(np.uint8).reshape(*x.shape,8)].sum(-1,dtype=np.uint8)

def audit_images(rows):
    good=[]; bad=[]; hs=[]; ds=[]
    for i,r in enumerate(rows):
        try:
            with Image.open(r['path']) as im:
                im.load(); rgb=np.array(im.convert('RGB')); h,w=rgb.shape[:2]
            g=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
            if min(h,w)<16 or g.std()<1: raise ValueError('tiny or nearly constant image')
            hv=[hash_image(a) for a in orientations(g)]
            good.append(dict(r,sha256=sha(r['path']),pixel_sha256=hashlib.sha256(str(rgb.shape).encode()+rgb.tobytes()).hexdigest(),height=h,width=w))
            hs.append([x[0] for x in hv]); ds.append([x[1] for x in hv])
        except Exception as e: bad.append(dict(r,reason=str(e)))
        if (i+1)%1000==0: print('Decoded and hashed',i+1,'/',len(rows),flush=True)
    return pd.DataFrame(good),pd.DataFrame(bad),np.array(hs,np.uint64),np.array(ds,np.uint64)

class UnionFind:
    def __init__(self,n): self.p=list(range(n))
    def find(self,a):
        while self.p[a]!=a: self.p[a]=self.p[self.p[a]]; a=self.p[a]
        return a
    def union(self,a,b):
        a,b=self.find(a),self.find(b)
        if a!=b: self.p[max(a,b)]=min(a,b)

# Compare canonical query vs all eight reference orientations, in bounded memory.
def hash_matches(hq,dq,hr,dr):
    owner=np.repeat(np.arange(len(hr)),hr.shape[1]); rh=hr.ravel(); rd=dr.ravel()
    for start in range(0,len(hq),HASH_BATCH):
        p=hamming(hq[start:start+HASH_BATCH,0],rh)
        a,b=np.where(p<=PHASH_THR)
        if len(a):
            xor=np.bitwise_xor(dq[start+a,0],rd[b]); dh=POP[xor.view(np.uint8).reshape(-1,8)].sum(1)
            keep=dh<=DHASH_THR
            for i,j,dd,pp in zip(a[keep],b[keep],dh[keep],p[a[keep],b[keep]]):
                yield int(start+i),int(owner[j]),int(pp),int(dd)

def augmented_stem(path):
    stem=Path(path).stem.lower()
    # Only use explicit augmentation markers, never arbitrary numeric suffixes alone.
    stem=re.sub(r'\s*\(\d+\)$','',stem)
    return re.sub(r'(?:[-_](?:rotated|rotation|rot|flipped|flip|augmented|aug|zoom|shift|brightness)\d*)+$','',stem)

# Cache small thumbnails for candidate verification, not model inputs.
# A high pixel similarity is corroboration only; no guarantee of patient identity.
from functools import lru_cache
@lru_cache(maxsize=20000)
def audit_thumb(path):
    with Image.open(path) as im:
        g=np.asarray(im.convert('L'))
    return cv2.resize(g,(64,64),interpolation=cv2.INTER_AREA).astype(np.float32)/255.0

def visual_match(a,b):
    x=audit_thumb(a); xx=x-x.mean(); nx=np.linalg.norm(xx)
    best=(-1.,1.)
    for v in orientations(audit_thumb(b)):
        vv=v-v.mean(); den=nx*np.linalg.norm(vv)
        if den<=1e-8: continue
        ncc=float((xx*vv).sum()/den)
        mae=float(np.abs(x-v).mean())
        if ncc>best[0]: best=(ncc,mae)
    return best

def manual_decisions():
    if REVIEW_CSV is None: return {}
    m=pd.read_csv(REVIEW_CSV,dtype=str).fillna(''); out={}
    for r in m.to_dict('records'):
        k=tuple(sorted((r['path_a'],r['path_b'])))
        d=r['decision'].strip().lower()
        if d not in ['same_acquisition','different']: raise ValueError('Invalid manual decision: '+d)
        if k in out and out[k]!=d: raise ValueError('Conflicting manual decisions: '+str(k))
        out[k]=d
    return out

def corroborate(a,b,review):
    decision=review.get(tuple(sorted((a,b))),'')
    if decision: return decision=='same_acquisition',np.nan,np.nan,'manual_'+decision
    ncc,mae=visual_match(a,b)
    strong=ncc>=NCC_THR and mae<=MAE_THR
    return strong,ncc,mae,'strong_visual_candidate' if strong else 'unresolved_screening_candidate'

def audit_groups(df,h,d):
    df=df.reset_index(drop=True).copy(); n=len(df)
    uf=UnionFind(n); exact=UnionFind(n); rows=[]; review=manual_decisions()
    def record_pair(i,j,kind,action,ph=None,dh=None,ncc=None,mae=None):
        rows.append(dict(i=i,j=j,path_a=df.path[i],path_b=df.path[j],label_a=int(df.y[i]),label_b=int(df.y[j]),reason=kind,action=action,phash=ph,dhash=dh,ncc=ncc,mae=mae))
    for key in ['sha256','pixel_sha256','patient_id','study_id']:
        for val,grp in df.groupby(key):
            if not val: continue
            ids=grp.index.to_list()
            for j in ids[1:]:
                i=ids[0]; uf.union(i,j)
                if key in ['sha256','pixel_sha256']: exact.union(i,j)
                record_pair(i,j,key,'exact_duplicate' if key in ['sha256','pixel_sha256'] else 'metadata_group')
    seen=set()
    def candidate(i,j,kind,ph=None,dh=None):
        if i==j: return
        i,j=sorted((i,j)); key=(i,j)
        if key in seen: return
        seen.add(key)
        if exact.find(i)==exact.find(j): return
        strong,ncc,mae,why=corroborate(df.path[i],df.path[j],review)
        if strong: uf.union(i,j)
        record_pair(i,j,kind,why,ph,dh,ncc,mae)
    # Filename families are candidates; verify pixel agreement or provenance.
    families={}
    for i,r in df.iterrows():
        stem=augmented_stem(r.path)
        k=(r.source,int(r.y),str(Path(r.path).parent),stem)
        if k in families: candidate(families[k],i,'filename_family_candidate')
        else: families[k]=i
    for i,j,ph,dh in hash_matches(h,d,h,d): candidate(i,j,'dual_hash_candidate',ph,dh)
    # Also honor manually established related acquisitions even when hashing missed them.
    lookup={p:i for i,p in enumerate(df.path)}
    for (a,b),decision in review.items():
        if decision=='same_acquisition' and a in lookup and b in lookup:
            i,j=lookup[a],lookup[b]; uf.union(i,j); record_pair(i,j,'manual_review','manual_same_acquisition')
    df['group_id']=[f'G{uf.find(i):06d}' for i in range(n)]
    df['duplicate_id']=[f'D{exact.find(i):06d}' for i in range(n)]
    cols=['i','j','path_a','path_b','label_a','label_b','reason','action','phash','dhash','ncc','mae']
    csv(pd.DataFrame(rows,columns=cols),'audit/internal_candidate_pairs.csv')
    # Only exact-copy label conflicts are quarantined automatically. Mixed-label
    # patient/near-image groups remain intact: these are not automatically mislabels.
    conflicts=set(df.groupby('duplicate_id').y.nunique().loc[lambda x:x>1].index)
    df['eligible']=~df.duplicate_id.isin(conflicts)
    df['exclusion_reason']=np.where(df.eligible,'','conflicting_exact_duplicate_labels')
    keep=df[df.eligible].sort_values(['source','path']).drop_duplicates('duplicate_id').index
    redundant=df.eligible & ~df.index.isin(keep)
    df.loc[redundant,['eligible','exclusion_reason']]=[False,'redundant_exact_copy']
    csv(df.groupby(['source','y','eligible','exclusion_reason'],dropna=False).size().reset_index(name='N'),'audit/internal_exclusion_summary.csv')
    g=df[df.eligible].groupby('group_id').agg(N=('y','size'),positive=('y','sum'),sources=('source','nunique')).reset_index().sort_values('N',ascending=False)
    csv(g,'audit/internal_group_sizes.csv')
    return df

def exact_copy_diagnostics(grouped):
    """Report why retention changed; never automatically approve a small cohort."""
    df=grouped.copy()
    summary=(df.groupby(['source','y','exclusion_reason'],dropna=False)
             .size().reset_index(name='N'))
    csv(summary,'audit/retention_by_source_class_reason.csv')
    components=[]
    for did,g in df.groupby('duplicate_id',sort=True):
        if len(g)<2: continue
        components.append(dict(duplicate_id=did,N=len(g),
            retained=int(g.eligible.sum()),fractured=int(g.y.sum()),
            nonfractured=int((g.y==0).sum()),unique_file_hashes=g.sha256.nunique(),
            unique_pixel_hashes=g.pixel_sha256.nunique(),sources=';'.join(sorted(g.source.unique())),
            conflicting_labels=bool(g.y.nunique()>1),representative=g.path.iloc[0],
            example_other=g.path.iloc[1]))
    c=pd.DataFrame(components,columns=['duplicate_id','N','retained','fractured','nonfractured','unique_file_hashes','unique_pixel_hashes','sources','conflicting_labels','representative','example_other'])
    c=c.sort_values(['conflicting_labels','N'],ascending=False)
    csv(c,'audit/exact_duplicate_components.csv')
    csv(df[df.duplicate_id.isin(c.loc[c.conflicting_labels.astype(bool),'duplicate_id'])], 'audit/conflicting_exact_labels.csv')
    checks=[]
    # One representative pair per selected component, deterministic selection:
    # largest components, then a random sample of the remaining components.
    # Hash equality is directly checked again from original files, not thumbnails.
    selected=pd.concat([c.head(20), c.sample(min(40,len(c)),random_state=SEED)]).drop_duplicates('duplicate_id')
    for r in selected.itertuples():
        a,b=r.representative,r.example_other
        with Image.open(a) as im: im.load(); x=np.array(im.convert('RGB'))
        with Image.open(b) as im: im.load(); y=np.array(im.convert('RGB'))
        file_equal=sha(a)==sha(b); rgb_equal=x.shape==y.shape and np.array_equal(x,y)
        checks.append(dict(duplicate_id=r.duplicate_id,path_a=a,path_b=b,file_equal=file_equal,decoded_RGB_equal=rgb_equal,pass_check=bool(file_equal or rgb_equal)))
    check=pd.DataFrame(checks,columns=['duplicate_id','path_a','path_b','file_equal','decoded_RGB_equal','pass_check'])
    csv(check,'audit/exact_duplicate_sample_verification.csv')
    if len(check) and not check.pass_check.all():
        raise RuntimeError('Exact-copy sample verification failed; investigate source files before training.')
    print('Internal exclusion breakdown:',flush=True)
    print(summary.to_string(index=False),flush=True)
    print('Exact-copy components:',len(c),'| sampled checks:',len(check),'| conflicting-label components:',int(c.conflicting_labels.sum()),flush=True)
    print('Unique file hashes:',df.sha256.nunique(),'| unique decoded RGB hashes:',df.pixel_sha256.nunique(),flush=True)
    return summary

def audit_signature(grouped,external):
    h=hashlib.sha256()
    cols=['path','y','source','sha256','pixel_sha256','group_id','duplicate_id','eligible','exclusion_reason','patient_id','study_id','anatomy','task']
    for name,frame in [('internal',grouped),*sorted(external.items())]:
        h.update(name.encode()); h.update(frame[cols].sort_values('path').to_csv(index=False).encode())
    h.update(str((SEED,K,PHASH_THR,DHASH_THR,NCC_THR,MAE_THR,MAX_GROUP_FRACTION)).encode())
    if REVIEW_CSV: h.update(sha(REVIEW_CSV).encode())
    if METADATA_CSV: h.update(sha(METADATA_CSV).encode())
    return h.hexdigest()

def external_audit(ext,eh,ed,internal,ih,id_,name):
    ext=ext.reset_index(drop=True).copy(); review=manual_decisions(); rows=[]; exact={}; bad=set()
    for i,r in internal.iterrows():
        for key in (r.sha256,r.pixel_sha256): exact.setdefault(key,[]).append(i)
    seen=set()
    def add(i,j,why,ph=None,dh=None):
        if (i,j) in seen: return
        seen.add((i,j)); a,b=ext.path[i],internal.path[j]
        decision=review.get(tuple(sorted((a,b))),'')
        if why=='exact_file_or_pixel_hash': exclude=True; status='exact_overlap'; ncc=mae=np.nan
        else:
            strong,ncc,mae,status=corroborate(a,b,review)
            # Conservative external policy: exclude direct unresolved candidates,
            # unless manually adjudicated different. Do not propagate weak chains.
            exclude=decision!='different'
        if exclude: bad.add(i)
        rows.append(dict(path_a=a,path_b=b,external_path=a,internal_path=b,external_y=int(ext.y[i]),internal_y=int(internal.y[j]),reason=why,status=status,excluded=exclude,phash=ph,dhash=dh,ncc=ncc,mae=mae))
    for i,r in ext.iterrows():
        for j in set(exact.get(r.sha256,[])+exact.get(r.pixel_sha256,[])): add(i,j,'exact_file_or_pixel_hash')
    for i,j,p,d in hash_matches(eh,ed,ih,id_): add(i,j,'dual_hash_candidate',p,d)
    # Manual cross-cohort matches also count, even if hash screening missed them.
    ei={p:i for i,p in enumerate(ext.path)}; ii={p:i for i,p in enumerate(internal.path)}
    for (a,b),decision in review.items():
        if decision!='same_acquisition': continue
        if a in ei and b in ii: add(ei[a],ii[b],'manual_overlap')
        if b in ei and a in ii: add(ei[b],ii[a],'manual_overlap')
    ids=set(internal.loc[internal.patient_id.ne(''),'patient_id'])
    bad.update(ext.index[ext.patient_id.ne('') & ext.patient_id.isin(ids)])
    u=UnionFind(len(ext)); redundant=UnionFind(len(ext))
    for col in ['patient_id','study_id','sha256','pixel_sha256']:
        for v,g in ext.groupby(col):
            if v:
                inds=g.index.to_list()
                for j in inds[1:]:
                    u.union(inds[0],j)
                    if col in ['sha256','pixel_sha256']: redundant.union(inds[0],j)
    # External grouping uses strong corroboration only; no approximate deletions.
    within=[]; visited=set()
    for i,j,p,d in hash_matches(eh,ed,eh,ed):
        if i==j: continue
        i,j=sorted((i,j))
        if (i,j) in visited or redundant.find(i)==redundant.find(j): continue
        visited.add((i,j)); strong,ncc,mae,status=corroborate(ext.path[i],ext.path[j],review)
        if strong: u.union(i,j)
        within.append(dict(path_a=ext.path[i],path_b=ext.path[j],phash=p,dhash=d,ncc=ncc,mae=mae,status=status))
    for (a,b),decision in review.items():
        if decision=='same_acquisition' and a in ei and b in ei: u.union(ei[a],ei[b])
    ext['group_id']=[f'{name}:{u.find(i)}' for i in ext.index]
    ext['duplicate_id']=[f'{name}:D{redundant.find(i)}' for i in ext.index]
    excluded_groups=set(ext.loc[list(bad),'group_id'])
    ext['eligible']=~ext.group_id.isin(excluded_groups)
    ext['exclusion_reason']=np.where(ext.eligible,'','potential_internal_overlap_or_related_group')
    if name!='mura':
        conflicts=set(ext.groupby('duplicate_id').y.nunique().loc[lambda x:x>1].index)
        conflict=ext.eligible & ext.duplicate_id.isin(conflicts)
        ext.loc[conflict,['eligible','exclusion_reason']]=[False,'conflicting_exact_duplicate_labels']
        keep=ext[ext.eligible].drop_duplicates('duplicate_id').index
        dup=ext.eligible & ~ext.index.isin(keep)
        ext.loc[dup,['eligible','exclusion_reason']]=[False,'redundant_exact_copy']
    csv(pd.DataFrame(rows,columns=['path_a','path_b','external_path','internal_path','external_y','internal_y','reason','status','excluded','phash','dhash','ncc','mae']),f'audit/{name}_candidate_pairs.csv')
    csv(pd.DataFrame(within,columns=['path_a','path_b','phash','dhash','ncc','mae','status']),f'audit/{name}_within_candidates.csv')
    csv(ext,f'audit/{name}_audit.csv')
    return ext[ext.eligible].copy().reset_index(drop=True)

# ----------------------- GROUP-DISJOINT PARTITIONS -----------------------
SPLIT_POLICY = 'balanced_group_multistart_v45'
SPLIT_RESTARTS = 48

def group_split(df, seed, n=5, holdout=False):
    """Assign indivisible groups by count balance, never by model results.
    For a single holdout, choose the most balanced of candidate bins; for CV,
    choose the assignment minimizing imbalance across all bins.
    """
    both(df, 'split input')
    df = df.sort_values('path').reset_index(drop=True)
    gids, inverse = np.unique(df.group_id.to_numpy(str), return_inverse=True)
    y = df.y.to_numpy(int)
    g = len(gids)
    neg = np.bincount(inverse, weights=(y == 0), minlength=g)
    pos = np.bincount(inverse, weights=(y == 1), minlength=g)
    if min((neg>0).sum(), (pos>0).sum()) < n:
        raise RuntimeError(f'Insufficient class group support for {n} partitions')
    # Main objectives: image count and each label count; soft source and
    # group count balance. A source confined to one group cannot be stratified.
    cols = [neg + pos, neg, pos, np.ones(g), (neg>0).astype(float), (pos>0).astype(float)]
    weights = [0.5, 1., 1., .05, .10, .10]
    for source in sorted(df.source.unique()):
        for label in [0,1]:
            counts = np.bincount(inverse, weights=((df.source.to_numpy()==source)&(y==label)), minlength=g)
            if (counts>0).sum() >= n:
                cols.append(counts); weights.append(.12)
            elif counts.sum():
                print(f'SPLIT: {source}/label={label} only {(counts>0).sum()} groups; source balance not enforceable.',flush=True)
    raw = np.column_stack(cols)
    target = raw.sum(axis=0)/n
    scaled = raw / np.maximum(target,1.) * np.sqrt(weights)
    goal = scaled.sum(axis=0)/n
    rng = np.random.default_rng(seed)
    best = None
    # Large groups are assigned first, small groups fill remaining deficits.
    # Seeded order perturbations and tie breaks are reproducible.
    magnitude = np.linalg.norm(scaled,axis=1)
    for attempt in range(SPLIT_RESTARTS):
        order = np.argsort(-(magnitude * rng.uniform(.75,1.25,g)),kind='stable')
        totals = np.zeros((n,scaled.shape[1])); assignment = np.full(g,-1,int)
        for i in order:
            delta = ((totals+scaled[i]-goal)**2-(totals-goal)**2).sum(axis=1)
            j = int(np.argmin(delta+rng.uniform(0,1e-10,n)))
            assignment[i]=j; totals[j]+=scaled[i]
        counts = np.zeros((n,6))
        np.add.at(counts,assignment,raw[:,:6])
        # Avoid pathological tiny holdouts or nearly single-class partitions.
        valid = ((counts[:,0]>=.5*target[0]) & (counts[:,0]<=1.5*target[0]) &
                 (counts[:,1]>=30) & (counts[:,2]>=30) &
                 (counts[:,4]>=3) & (counts[:,5]>=3))
        losses = ((totals-goal)**2).sum(axis=1)
        if holdout:
            # The complement must have both labels and sufficient group support.
            valid &= ((raw[:,1].sum()-counts[:,1]>=30)&(raw[:,2].sum()-counts[:,2]>=30)&
                      (raw[:,4].sum()-counts[:,4]>=n)&(raw[:,5].sum()-counts[:,5]>=n))
            if not valid.any(): continue
            j = int(np.argmin(np.where(valid,losses,np.inf)))
            score = (float(losses[j]), float(losses.sum()))
            bins = [j]
        else:
            if not valid.all(): continue
            score = (float(losses.sum()), float(losses.max()))
            bins = list(range(n))
        if best is None or score < best[0]: best = (score,assignment.copy(),bins)
    if best is None:
        raise RuntimeError('Balanced group split infeasible under size/class-support guards; review group composition without splitting groups.')
    _,assignment,bins=best
    for j in bins:
        mask=assignment[inverse]==j
        tr=df.loc[~mask].copy().reset_index(drop=True); va=df.loc[mask].copy().reset_index(drop=True)
        assert set(tr.group_id).isdisjoint(va.group_id)
        both(tr,'group training'); both(va,'group validation')
        print(f'SPLIT balanced: N={len(va)}/{len(df)} ({len(va)/len(df):.1%}), positive={int(va.y.sum())}, negative={int((va.y==0).sum())}, groups={va.group_id.nunique()}',flush=True)
        yield tr,va

def create_splits(internal):
    dev,test=next(group_split(internal,SEED,K,holdout=True))
    work,cal=next(group_split(dev,SEED+1,K,holdout=True))
    folds=[]
    for k,(outer_train,val) in enumerate(group_split(work,SEED+2,K),1):
        train,select=next(group_split(outer_train,SEED+100+k,K,holdout=True))
        for a,b in itertools.combinations([train,select,val,cal,test],2): assert set(a.group_id).isdisjoint(b.group_id)
        assert set(pd.concat([train,select,val,cal,test]).path)==set(internal.path)
        folds.append((train,select,val))
        for name,d in [('train',train),('select',select),('outer_val',val)]: csv(d,f'splits/fold{k}_{name}.csv')
    outer=pd.concat([f[2] for f in folds]); assert outer.path.is_unique and set(outer.path)==set(work.path)
    for name,d in [('development',dev),('work',work),('calibration',cal),('internal_test',test)]: csv(d,f'splits/{name}.csv')
    source_rows=[]
    for k,parts in [(0,[('calibration',cal),('internal_test',test)])]+[(i,[('train',a),('checkpoint_selection',b),('outer_validation',c)]) for i,(a,b,c) in enumerate(folds,1)]:
        for name,d in parts:
            for (s,y),z in d.groupby(['source','y']): source_rows.append(dict(fold=k,partition=name,source=s,y=y,N=len(z),groups=z.group_id.nunique()))
    csv(pd.DataFrame(source_rows),'results/partition_source_class_counts.csv')
    return folds,cal,test

def split_signature(folds,cal,test):
    h=hashlib.sha256(SPLIT_POLICY.encode())
    for name,d in [('calibration',cal),('test',test)]+[(f'{k}_{name}',d) for k,fold in enumerate(folds,1) for name,d in zip(['train','selection','outer'],fold)]:
        h.update(name.encode()); h.update(d[['path','y','group_id']].sort_values('path').to_csv(index=False).encode())
    return h.hexdigest()

# --------------------- ORIGINAL V3 IMAGE CLEANING ---------------------
def _apply_clahe(img_rgb_uint8):
    lab = cv2.cvtColor(img_rgb_uint8, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l2 = clahe.apply(l)
    lab2 = cv2.merge((l2, a, b))
    return cv2.cvtColor(lab2, cv2.COLOR_LAB2RGB)


def _clean_xray_core(img_uint8, debug=False, isolation_frac=0.35, bg_tolerance=30, ring_px=20):
    img = np.asarray(img_uint8)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    if img.shape[-1] == 1:
        img = cv2.cvtColor(img[..., 0], cv2.COLOR_GRAY2RGB)
    img = img.astype(np.uint8)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    thresh_val = max(10, int(np.percentile(gray, 2)) + 5)
    mask = gray > thresh_val
    if mask.any():
        ys, xs = np.where(mask)
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        if (y1 - y0) > 0.3 * gray.shape[0] and (x1 - x0) > 0.3 * gray.shape[1]:
            img = img[y0:y1, x0:x1]
            gray = gray[y0:y1, x0:x1]

    h, w = gray.shape
    if h < 8 or w < 8:
        return img, np.zeros((h, w), dtype=np.uint8)

    bg_level = float(np.percentile(gray, 5))
    BG_TOLERANCE = bg_tolerance
    ISOLATION_FRAC = isolation_frac
    RING_PX = ring_px

    def _isolated_bg_fraction(component_mask):
        kernel = np.ones((RING_PX, RING_PX), np.uint8)
        dilated = cv2.dilate(component_mask.astype(np.uint8), kernel, iterations=1) > 0
        ring = dilated & (~component_mask)
        if ring.sum() == 0:
            return 0.0
        ring_vals = gray[ring].astype(np.float32)
        return float((ring_vals <= (bg_level + BG_TOLERANCE)).mean())

    margin = max(4, int(0.20 * min(h, w)))
    border_mask = np.zeros_like(gray, dtype=bool)
    border_mask[:margin, :] = True
    border_mask[-margin:, :] = True
    border_mask[:, :margin] = True
    border_mask[:, -margin:] = True

    border_pixels = gray[border_mask]
    bright_thr = 200
    if border_pixels.size > 0 and border_pixels.max() > border_pixels.min():
        otsu_thr, _ = cv2.threshold(
            border_pixels.reshape(-1, 1).astype(np.uint8), 0, 255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        bright_thr = max(160, int(otsu_thr))

    _, bright = cv2.threshold(gray, bright_thr, 255, cv2.THRESH_BINARY)
    bright = (bright > 0) & border_mask
    bright_u8 = (bright.astype(np.uint8)) * 255
    inpaint_mask = np.zeros_like(gray, dtype=np.uint8)
    if bright_u8.any():
        bright_u8 = cv2.dilate(bright_u8, np.ones((5, 5), np.uint8), iterations=1)
        n_labels, label_im, stats_, _ = cv2.connectedComponentsWithStats(bright_u8, connectivity=8)
        for lbl in range(1, n_labels):
            area = stats_[lbl, cv2.CC_STAT_AREA]
            if area < 12:
                continue
            if area > 0.60 * (border_mask.sum()):
                continue
            comp_mask = (label_im == lbl)
            frac = _isolated_bg_fraction(comp_mask)
            keep = frac >= ISOLATION_FRAC
            if debug:
                print(f"      [margin-pass] area={area} isolation_frac={frac:.3f} "
                      f"thr={ISOLATION_FRAC} -> {'INPAINT' if keep else 'skip (embedded)'}")
            if not keep:
                continue
            inpaint_mask[comp_mask] = 255

    _, sat = cv2.threshold(gray, 245, 255, cv2.THRESH_BINARY)
    if sat.any():
        n_labels_s, label_im_s, stats_s, _ = cv2.connectedComponentsWithStats(sat, connectivity=8)
        for lbl in range(1, n_labels_s):
            area = stats_s[lbl, cv2.CC_STAT_AREA]
            bw = stats_s[lbl, cv2.CC_STAT_WIDTH]
            bh = stats_s[lbl, cv2.CC_STAT_HEIGHT]
            if area < 8 or area > 0.01 * h * w:
                continue
            if bw > 0.15 * w or bh > 0.15 * h:
                continue
            comp_mask = (label_im_s == lbl)
            frac = _isolated_bg_fraction(comp_mask)
            keep = frac >= ISOLATION_FRAC
            if debug:
                print(f"      [sat-pass]    area={area} isolation_frac={frac:.3f} "
                      f"thr={ISOLATION_FRAC} -> {'INPAINT' if keep else 'skip (embedded)'}")
            if not keep:
                continue
            inpaint_mask[comp_mask] = 255

    if inpaint_mask.any():
        inpaint_mask = cv2.dilate(inpaint_mask, np.ones((3, 3), np.uint8), iterations=1)
        img = cv2.inpaint(img, inpaint_mask, 3, cv2.INPAINT_TELEA)

    img = _apply_clahe(img.astype(np.uint8))
    return img.astype(np.uint8), inpaint_mask

# Cache includes source content and version. Aspect ratio preserved via padding.
PREPROCESS_VERSION='v4_crop_inpaint_clahe_pad_standardize_1'
def cache_image(r,variant):
    cp=OUT/'cache'/f'{variant}_{r.sha256}_{PREPROCESS_VERSION}.png'
    side=cp.with_suffix('.json')
    if cp.exists():
        try:
            with Image.open(cp) as im:
                im.load()
                if im.size!=(320,320) or im.mode!='RGB': raise ValueError('bad cache shape')
            if side.is_file(): return str(cp),float(json.loads(side.read_text())['inpaint_fraction'])
            # Old cache without provenance: regenerate to preserve preprocessing statistics.
        except Exception:
            cp.unlink(missing_ok=True)
    with Image.open(r.path) as im: a=np.array(im.convert('RGB'))
    fraction=0.
    if variant=='full':
        a,mask=_clean_xray_core(a); fraction=float((mask>0).mean())
    h,w=a.shape[:2]; scale=320/max(h,w); nh,nw=max(1,round(h*scale)),max(1,round(w*scale))
    a=cv2.resize(a,(nw,nh),interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_LINEAR)
    canvas=np.zeros((320,320,3),np.uint8); top=(320-nh)//2; left=(320-nw)//2
    canvas[top:top+nh,left:left+nw]=a
    tmp=cp.with_suffix('.tmp.png'); Image.fromarray(canvas).save(tmp); tmp.replace(cp)
    tmp_meta=side.with_suffix('.json.tmp'); tmp_meta.write_text(json.dumps({'inpaint_fraction':fraction})); tmp_meta.replace(side)
    return str(cp),fraction

def prepare_cache(df,variant):
    df=df.copy(); paths=[]; fractions=[]
    for i,r in enumerate(df.itertuples(),1):
        p,f=cache_image(r,variant); paths.append(p); fractions.append(f)
        if i%1000==0 or i==len(df): print(f'CACHE {variant}: {i}/{len(df)}',flush=True)
    df['cache_path']=paths; df['inpaint_fraction']=fractions; return df

# TensorFlow is imported lazily to allow offline audit/metric unit tests.
tf=None; keras=None; kh=None

def preserve_legacy_environment():
    # Called after optional output restoration and BEFORE init_tf overwrites environment.json.
    old=OUT/'logs'/'environment.json'; backup=OUT/'logs'/'environment_v45_final_r1.json'
    if old.is_file():
        meta=json.loads(old.read_text())
        if meta.get('release_id')==LEGACY_RELEASE_ID:
            if backup.exists() and backup.read_bytes()!=old.read_bytes():
                raise RuntimeError('Two different legacy environment records; restore a coherent output directory.')
            if not backup.exists(): shutil.copy2(old,backup)


def compatible_legacy_environment():
    path=OUT/'logs'/'environment_v45_final_r1.json'
    if not path.is_file(): return None
    raw=path.read_bytes(); old=json.loads(raw); new=json.loads((OUT/'logs'/'environment.json').read_text())
    if old.get('release_id')!=LEGACY_RELEASE_ID: return None
    # The implementation fix does not change architecture, training schedule,
    # preprocessing or inputs of these four legacy model families. All other
    # environment fields must match; do not silently migrate changed configs.
    ignore={'release_id','script_hash'}
    if {k:v for k,v in old.items() if k not in ignore}!={k:v for k,v in new.items() if k not in ignore}:
        print('Legacy environment differs; legacy completion markers cannot be reused.',flush=True)
        return None
    return raw


def fold_fingerprint(env_bytes,tr,sel,val,targets):
    signature=hashlib.sha256(); signature.update(env_bytes)
    for d in [tr,sel,val,*targets.values()]:
        signature.update(d[['path','sha256','y','group_id']].to_csv(index=False).encode())
    return signature.hexdigest()


def legacy_stage_agrees(name,k,variant):
    # A formerly frozen checkpoint must also agree with its predictions obtained
    # BEFORE fine tuning, not just with a later rebuild of the selected model.
    ident=f'{variant}_{name}_fold{k}'
    meta=json.loads((OUT/'logs'/f'{ident}_training.json').read_text())
    integrity=json.loads((OUT/'logs'/f'{ident}_checkpoint_integrity.json').read_text())
    if not np.isfinite(float(integrity['max_abs_prediction_diff'])): return False
    if not np.isclose(float(integrity['outer_auc_live']),float(integrity['outer_auc_reload']),atol=1e-5,rtol=1e-5): return False
    if name in ['CNN','ALEXNET']: return meta['selected']=='scratch'
    stage=meta['selected']
    if stage not in ['frozen','fine_tuned']: return False
    a=load_pred(name,k,variant,'outer_cv'); b=load_pred(name,k,variant,stage+'_outer')
    return a.path.equals(b.path) and a.y.equals(b.y) and np.allclose(a.prob.to_numpy(float),b.prob.to_numpy(float),atol=1e-5,rtol=1e-5)


def init_tf():
    global tf,keras,kh
    import tensorflow as tf
    import keras
    try:
        import keras_hub as kh
    except ImportError as e:
        raise RuntimeError('Install a TensorFlow-compatible keras-hub before running (Kaggle Internet on). Do not silently substitute the ViT.') from e
    if keras.backend.backend()!='tensorflow': raise RuntimeError('Keras TensorFlow backend required; restart kernel')
    for g in tf.config.list_physical_devices('GPU'):
        try: tf.config.experimental.set_memory_growth(g,True)
        except RuntimeError: pass
    keras.utils.set_random_seed(SEED)
    try: tf.config.experimental.enable_op_determinism()
    except Exception as e: print('Deterministic ops unavailable:',e)
    new_env=dict(python=platform.python_version(),tensorflow=tf.__version__,keras=keras.__version__,keras_hub=kh.__version__,gpu=[str(g) for g in tf.config.list_physical_devices('GPU')],seed=SEED,batch=BATCH,epochs=[EPOCHS_HEAD,EPOCHS_FINE,EPOCHS_SCRATCH],learning_rates=[HEAD_LR,CNN_FINE_LR,VIT_FINE_LR,SCRATCH_LR],hash_thresholds=[PHASH_THR,DHASH_THR],visual_thresholds=[NCC_THR,MAE_THR],review_sha=sha(PAIR_REVIEW_CSV) if PAIR_REVIEW_CSV else None,group_policy=ACTIVE_POLICY,bootstrap=[BOOT,PAIR_BOOT],preset=VIT_PRESET,script_hash=sha(__file__) if '__file__' in globals() and Path(__file__).is_file() else RELEASE_ID,release_id=RELEASE_ID,export_full_models=EXPORT_FULL_MODELS,run_ablation=RUN_ABLATION,preprocess_version=PREPROCESS_VERSION)
    env_path=OUT/'logs/environment.json'
    if env_path.is_file() and list((OUT/'logs').glob('*_complete.json')):
        previous=json.loads(env_path.read_text())
        if previous.get('release_id')==RELEASE_ID:
            if {k:v for k,v in previous.items() if k!='script_hash'}!={k:v for k,v in new_env.items() if k!='script_hash'}:
                raise RuntimeError('R2 training environment/configuration changed; existing runs preserved. Restore original environment or use a separate output directory.')
            print('Preserving exact R2 environment bytes for resume fingerprints.',flush=True)
            return
    js(new_env,'logs/environment.json')

def size_for(name): return 299 if name=='INCEPTION' else 224

def standardize(img):
    # Use foreground statistics; preserve black background rather than brightening it.
    fg=tf.reduce_mean(img,axis=-1)>20.
    pix=tf.boolean_mask(img,fg)
    mean,std=tf.cond(tf.size(pix)>100,lambda:(tf.reduce_mean(pix),tf.math.reduce_std(pix)),lambda:(tf.reduce_mean(img),tf.math.reduce_std(img)))
    enhanced=tf.clip_by_value((img-mean)*tf.minimum(50./tf.maximum(std,1e-3),3.)+127.5,0.,255.)
    return tf.where(fg[...,None],enhanced,img)

def dataset(df,name,variant='full',training=False,seed=SEED):
    s=size_for(name)
    y=df.y.to_numpy(np.float32); paths=df.cache_path.to_numpy(str)
    if training:
        counts=np.bincount(y.astype(int),minlength=2); w=(len(y)/(2*counts))[y.astype(int)].astype(np.float32)
        ds=tf.data.Dataset.from_tensor_slices((paths,y,w)).shuffle(len(y),seed=seed,reshuffle_each_iteration=True)
    else: ds=tf.data.Dataset.from_tensor_slices((paths,y))
    def load(path):
        x=tf.io.decode_png(tf.io.read_file(path),channels=3); x=tf.image.resize(x,(s,s),antialias=True)
        x=tf.cast(x,tf.float32)
        if variant=='full': x=standardize(x)
        return tf.ensure_shape(x,(s,s,3))
    if training:
        ds=ds.map(lambda p,l,w:(load(p),tf.reshape(l,(1,)),w),num_parallel_calls=tf.data.AUTOTUNE,deterministic=True)
    else: ds=ds.map(lambda p,l:(load(p),tf.reshape(l,(1,))),num_parallel_calls=tf.data.AUTOTUNE,deterministic=True)
    # No ignore_errors(): every prediction must correspond to a manifest row.
    return ds.batch(BATCH).prefetch(2)

def create_model(name,variant='full',pretrained=True):
    L=keras.layers; s=size_for(name); inp=keras.Input((s,s,3),name='radiograph_0_255')
    # AUGMENTATION always BEFORE architecture-specific normalization; inference disables it.
    x=keras.Sequential([L.RandomFlip('horizontal'),L.RandomRotation(.10,fill_mode='constant'),L.RandomZoom(.15,fill_mode='constant'),L.RandomTranslation(.08,.08,fill_mode='constant'),L.RandomContrast(.15),L.RandomBrightness(.047,value_range=(0,255))],name='training_augmentation')(inp)
    # Keras random contrast can vary by version; explicit clipping before normalization.
    x=keras.ops.clip(x,0.,255.)
    base=None
    if name=='CNN':
        x=L.Rescaling(1./255)(x); x=L.Conv2D(32,3,activation='relu')(x); x=L.MaxPool2D()(x); x=L.Conv2D(64,3,activation='relu')(x); x=L.GlobalAveragePooling2D()(x)
    elif name=='ALEXNET':
        # Preserve V3's deliberately shallow AlexNet-inspired baseline, not full AlexNet.
        x=L.Rescaling(1./255)(x); x=L.Conv2D(96,11,strides=4,activation='relu')(x); x=L.MaxPool2D()(x); x=L.GlobalAveragePooling2D()(x)
    elif name=='VIT':
        # Explicit preset converter: same transformation during fit and direct inference.
        # Functional wrapper around backbone avoids Task.predict preprocessing asymmetry.
        converter=kh.layers.ImageConverter.from_preset(VIT_PRESET)
        # Read normalization from the preset by evaluating its actual transform.
        # Already resized square inputs: assert the preset acts as channelwise affine map.
        zeros=np.zeros((1,s,s,3),np.float32); ones=np.ones_like(zeros)*255.
        offset=np.asarray(converter(zeros))[0,0,0,:]
        scale=(np.asarray(converter(ones))[0,0,0,:]-offset)/255.
        probe=np.random.default_rng(7).uniform(0,255,size=(1,s,s,3)).astype(np.float32)
        actual=np.asarray(converter(probe)); expected=probe*scale+offset
        if actual.shape!=expected.shape or not np.allclose(actual,expected,atol=2e-5,rtol=2e-5):
            raise RuntimeError('ViT preset preprocessing is not the expected affine transform; inspect converter.')
        x=L.Rescaling(scale=scale.tolist(),offset=offset.tolist(),name='vit_preset_normalization')(x)
        base=kh.models.ViTBackbone.from_preset(VIT_PRESET,load_weights=pretrained)
        base.trainable=False; x=base(x)
        if len(x.shape)!=3: raise RuntimeError(f'Unexpected ViT backbone shape: {x.shape}')
        x=x[:,0,:]
    else:
        weights='imagenet' if pretrained else None
        if name=='RESNET':
            x=keras.applications.resnet50.preprocess_input(x); base=keras.applications.ResNet50(include_top=False,weights=weights,input_shape=(s,s,3))
        elif name=='INCEPTION':
            x=keras.applications.inception_v3.preprocess_input(x); base=keras.applications.InceptionV3(include_top=False,weights=weights,input_shape=(s,s,3))
        elif name=='EFFNET':
            # Keras EfficientNet includes rescaling internally, expects 0..255.
            # ImageNet adds a weight-independent Rescaling operation in Keras.
            # Use the identical topology for ALL restores, including explainability.
            # ImageNet weights are overwritten by the trained checkpoint.
            base=keras.applications.EfficientNetB0(include_top=False,weights='imagenet',input_shape=(s,s,3))
        else: raise ValueError(name)
        base.trainable=False; x=L.GlobalAveragePooling2D()(base(x,training=False))
    if base is not None: x=L.Dense(256,activation='gelu',kernel_regularizer=keras.regularizers.l2(1e-4))(x)
    x=L.Dropout(.3)(x); out=L.Dense(1,activation='sigmoid',dtype='float32',name='fracture_score')(x)
    return keras.Model(inp,out,name=name),base

def fine_tune(base,name):
    base.trainable=True
    for layer in base.layers: layer.trainable=False
    if name=='VIT':
        # Unfreeze complete last 2 encoder blocks, not an arbitrary 30% of layers.
        # KerasHub releases use either a nested ViTEncoder or flat transformer blocks.
        nested=next((l for l in base.layers if hasattr(l,'encoder_layers')),None)
        if nested is not None:
            nested.trainable=True
            blocks=list(nested.encoder_layers)
            for l in blocks: l.trainable=False
            if hasattr(nested,'layer_norm'): nested.layer_norm.trainable=True
        else:
            blocks=[l for l in base.layers if len(l.weights)>0 and ('transformer' in type(l).__name__.lower() or 'encoderblock' in type(l).__name__.lower())]
        if len(blocks)<2: raise RuntimeError('Cannot identify ViT blocks; inspect backbone layer names: '+str([(l.name,type(l).__name__) for l in base.layers]))
        for layer in blocks[-2:]: layer.trainable=True
        for layer in base.layers:
            if isinstance(layer,keras.layers.LayerNormalization): layer.trainable=True
    else:
        for layer in base.layers[-max(1,int(.30*len(base.layers))):]:
            if not isinstance(layer,keras.layers.BatchNormalization): layer.trainable=True
    if not base.trainable_weights: raise RuntimeError('Fine-tuning unfreezes no backbone weights')
    return ([l.name for l in blocks[-2:]] if name=='VIT' else [l.name for l in base.layers if l.trainable and len(l.weights)])

def compile_model(model,name,lr):
    opt=keras.optimizers.AdamW(learning_rate=lr,weight_decay=1e-4,clipnorm=1.) if name=='VIT' else keras.optimizers.Adam(learning_rate=lr,clipnorm=1.)
    model.compile(optimizer=opt,loss=keras.losses.BinaryCrossentropy(),metrics=[keras.metrics.AUC(name='auc',num_thresholds=1000),keras.metrics.BinaryAccuracy(name='accuracy',threshold=0.5)],jit_compile=False)

def predict(model,df,name,variant):
    p=[]; ys=[]
    for x,y in dataset(df,name,variant):
        p.extend(np.asarray(model(x,training=False)).reshape(-1)); ys.extend(np.asarray(y).reshape(-1))
    p=np.asarray(p,dtype=float); ys=np.asarray(ys,dtype=int)
    assert np.array_equal(ys,df.y.to_numpy()) and len(p)==len(df) and np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
    return p

def atomic_weights(model,path):
    path=Path(path)
    tmp=path.with_name(path.name.replace('.weights.h5','.tmp.weights.h5'))
    tmp.unlink(missing_ok=True)
    model.save_weights(tmp)
    if not tmp.is_file() or tmp.stat().st_size==0: raise RuntimeError('Empty checkpoint: '+str(tmp))
    tmp.replace(path)

def phase(model,name,tr,sel,variant,epochs,lr,path,seed):
    compile_model(model,name,lr)
    # Exact AUROC on checkpoint-selection data, never on outer validation or test.
    # Store the best epoch predictions and use them to validate weights restoration.
    class ExactBest(keras.callbacks.Callback):
        def __init__(self):
            super().__init__(); self.best=-np.inf; self.best_p=None
        def on_epoch_end(self,epoch,logs=None):
            p=predict(self.model,sel,name,variant); a=roc_auc_score(sel.y,p)
            logs['val_exact_auc']=a
            if not np.isfinite(a): raise RuntimeError('Nonfinite selection AUROC')
            if a>self.best:
                atomic_weights(self.model,path); self.best=a; self.best_p=p.copy()
            print(f' exact_selection_AUC={a:.5f} best={self.best:.5f}',flush=True)
    best=ExactBest(); path.unlink(missing_ok=True)
    cb=[best,keras.callbacks.EarlyStopping(monitor='val_exact_auc',mode='max',patience=PATIENCE),keras.callbacks.TerminateOnNaN()]
    hist=model.fit(dataset(tr,name,variant,True,seed),validation_data=dataset(sel,name,variant),epochs=epochs,callbacks=cb,verbose=2)
    if best.best_p is None or not path.is_file(): raise RuntimeError('No valid checkpoint saved')
    model.load_weights(path); p=predict(model,sel,name,variant); a=roc_auc_score(sel.y,p)
    if not np.allclose(p,best.best_p,atol=1e-5,rtol=1e-5) or abs(a-best.best)>1e-5:
        raise RuntimeError('Best-epoch prediction integrity failed: '+str(path))
    return a,pd.DataFrame(hist.history)

def train_fold(name,k,tr,sel,val,targets,variant):
    ident=f'{variant}_{name}_fold{k}'
    fingerprint=fold_fingerprint((OUT/'logs'/'environment.json').read_bytes(),tr,sel,val,targets)
    done=OUT/'logs'/f'{ident}_complete.json'
    expected=[OUT/'checkpoints'/f'{ident}.weights.h5',OUT/'logs'/f'{ident}_training.json',OUT/'logs'/f'{ident}_checkpoint_integrity.json',OUT/'predictions'/f'{ident}_outer_cv.csv',*[OUT/'predictions'/f'{ident}_{target}.csv' for target in targets]]
    if name not in ['CNN','ALEXNET']: expected.extend([OUT/'predictions'/f'{ident}_{stage}_outer.csv' for stage in ['frozen','fine_tuned']])
    expected.extend([OUT/'logs'/f'{ident}_history.csv',OUT/'results'/f'{ident}_incremental_metrics.csv',OUT/'logs'/f'{ident}_model_spec.json'])
    if EXPORT_FULL_MODELS: expected.append(OUT/'checkpoints'/f'{ident}.keras')
    if RESUME and done.exists():
        old=json.loads(done.read_text()); hashes=old.get('artifact_sha256',{})
        artifacts_ok=all(p.is_file() and p.stat().st_size>0 and hashes.get(str(p.relative_to(OUT)))==sha(p) for p in expected)
        if artifacts_ok and old.get('fingerprint')==fingerprint:
            print('RESUME verified completed fold:',ident,flush=True); return
        if artifacts_ok and name in LEGACY_MODELS:
            legacy=compatible_legacy_environment()
            if legacy is not None and old.get('fingerprint')==fold_fingerprint(legacy,tr,sel,val,targets) and legacy_stage_agrees(name,k,variant):
                # Keep original saved weights, statistics and history. Record a
                # separate migration record, and promote only the fingerprint.
                js(dict(legacy_fingerprint=old['fingerprint'],new_fingerprint=fingerprint,legacy_release=LEGACY_RELEASE_ID,new_release=RELEASE_ID,artifact_hashes_verified=True,selected_stage_predictions_verified=True),f'logs/{ident}_resume_migration.json')
                old['legacy_fingerprint']=old['fingerprint']; old['fingerprint']=fingerprint
                js(old,f'logs/{ident}_complete.json')
                print('RESUME verified legacy completed fold:',ident,flush=True); return
        raise RuntimeError('Existing completed fold has incompatible fingerprint or missing/changed artifact: '+ident+'. Restore its original files; refusing to overwrite completed results.')
    if EXECUTION_MODE=='REPORTS_ONLY': raise RuntimeError('REPORTS_ONLY prohibits training: '+ident)
    if done.exists(): raise RuntimeError('Completion marker exists but was not verified: '+ident)
    print('\nTRAIN',ident,'N=',len(tr),len(sel),len(val),flush=True)
    seed=seed_value(name,k); keras.backend.clear_session(); gc.collect(); keras.utils.set_random_seed(seed)
    model,base=create_model(name,variant); n0=sum(int(np.prod(w.shape)) for w in model.trainable_weights); nall=model.count_params()
    ck1=OUT/'checkpoints'/f'{ident}_phase1.weights.h5'; ck2=OUT/'checkpoints'/f'{ident}_phase2.weights.h5'; final=OUT/'checkpoints'/f'{ident}.weights.h5'
    t=time.perf_counter(); a1,h1=phase(model,name,tr,sel,variant,EPOCHS_HEAD if base is not None else EPOCHS_SCRATCH,HEAD_LR if base is not None else SCRATCH_LR,ck1,seed)
    h1['phase']='head_or_scratch'; h1['epoch']=np.arange(1,len(h1)+1)
    # Capture the actual best phase predictions before changing trainable flags.
    p1_selection=predict(model,sel,name,variant)
    p1_outer=predict(model,val,name,variant)
    a2=np.nan; layers=[]; n2=n0; histories=[h1]
    p2_selection=p2_outer=None
    if base is not None:
        layers=fine_tune(base,name); n2=sum(int(np.prod(w.shape)) for w in model.trainable_weights)
        a2,h2=phase(model,name,tr,sel,variant,EPOCHS_FINE,VIT_FINE_LR if name=='VIT' else CNN_FINE_LR,ck2,seed+1)
        h2['phase']='fine_tune'; h2['epoch']=np.arange(1,len(h2)+1); histories.append(h2)
        p2_selection=predict(model,sel,name,variant); p2_outer=predict(model,val,name,variant)
        for stage,pr in [('frozen',p1_outer),('fine_tuned',p2_outer)]:
            csv(pred_frame(val,pr,name,k,variant,stage),f'predictions/{ident}_{stage}_outer.csv')
    selected='fine_tuned' if np.isfinite(a2) and a2>a1 else ('frozen' if base is not None else 'scratch')
    selected_path=ck2 if selected=='fine_tuned' else ck1
    before=p2_selection if selected=='fine_tuned' else p1_selection
    p_outer=p2_outer if selected=='fine_tuned' else p1_outer
    elapsed=time.perf_counter()-t
    direct_auc=roc_auc_score(val.y,p_outer)
    # Restore the selected PHASE checkpoint in a freshly constructed, uncompiled
    # model of the same architecture and trainable structure. Never restore a
    # frozen checkpoint into a model that just finished fine-tuning.
    del model,base; keras.backend.clear_session(); gc.collect()
    model,base=create_model(name,variant,pretrained=False)
    if selected=='fine_tuned': fine_tune(base,name)
    model.load_weights(selected_path)
    after=predict(model,sel,name,variant); after_outer=predict(model,val,name,variant)
    diff=float(max(np.max(np.abs(before-after)),np.max(np.abs(p_outer-after_outer))))
    integrity=dict(model=name,fold=k,variant=variant,selected=selected,max_abs_prediction_diff=diff,outer_auc_live=direct_auc,outer_auc_reload=roc_auc_score(val.y,after_outer),selection_auc_live=roc_auc_score(sel.y,before),selection_auc_reload=roc_auc_score(sel.y,after),reference='selected_phase_before_any_trainability_change')
    js(integrity,f'logs/{ident}_checkpoint_integrity.json')
    if not np.allclose(p_outer,after_outer,atol=1e-5,rtol=1e-5) or not np.allclose(before,after,atol=1e-5,rtol=1e-5): raise RuntimeError(f'Checkpoint integrity failure: {integrity}')
    # The selected model is uncompiled: persist verified weights without optimizer state.
    atomic_weights(model,final)
    probe=sel.iloc[:min(32,len(sel))]
    # Re-read the final weights file and check that the published file is valid.
    model.load_weights(final)
    if not np.allclose(after[:len(probe)],predict(model,probe,name,variant),atol=1e-5,rtol=1e-5): raise RuntimeError('Final saved weights verification failed: '+ident)
    js(dict(model=name,variant=variant,fold=k,selected=selected,input_size=size_for(name),input_range=[0,255],preprocess_version=PREPROCESS_VERSION,architecture='create_model in this script',weights_sha256=sha(final),label_positive='fracture',release=RELEASE_ID),f'logs/{ident}_model_spec.json')
    if EXPORT_FULL_MODELS:
        dest=OUT/'checkpoints'/f'{ident}.keras'; tmp=dest.with_name(ident+'.tmp.keras'); tmp.unlink(missing_ok=True)
        model.save(tmp); tmp.replace(dest)
        # Optional native-model export verified independently of weights reconstruction.
        exported=keras.models.load_model(dest,compile=False)
        export_p=predict(exported,probe,name,variant)
        if not np.allclose(export_p,after[:len(probe)],atol=1e-5,rtol=1e-5): raise RuntimeError('Optional full-model export mismatch: '+ident)
        del exported
    hist=pd.concat(histories,ignore_index=True); csv(hist,f'logs/{ident}_history.csv')
    fig,ax=plt.subplots(figsize=(6,4)); offset=0
    for h in histories:
        xx=np.arange(1,len(h)+1)+offset; ax.plot(xx,h.val_exact_auc,label=str(h.phase.iloc[0])); offset+=len(h)
    ax.set(xlabel='Epoch',ylabel='Exact selection AUROC',title=ident); ax.legend(); fig.tight_layout(); fig.savefig(OUT/'figures'/f'{ident}_learning_curve.png',dpi=160); plt.close(fig)
    csv(pred_frame(val,after_outer,name,k,variant,'outer_cv'),f'predictions/{ident}_outer_cv.csv')
    for target,df in targets.items():
        p=predict(model,df,name,variant); csv(pred_frame(df,p,name,k,variant,target),f'predictions/{ident}_{target}.csv')
    # Warmup and synchronization via conversion to numpy; batch throughput not single-image latency.
    x,_=next(iter(dataset(sel,name,variant))); _=np.asarray(model(x,training=False)); times=[]
    for _ in range(10):
        t0=time.perf_counter(); _=np.asarray(model(x,training=False)); times.append(time.perf_counter()-t0)
    js(dict(model=name,fold=k,variant=variant,total_params=nall,phase1_trainable=n0,phase2_trainable=n2,selected=selected,selection_auc_head=a1,selection_auc_fine=a2,train_seconds=elapsed,weights_mb=final.stat().st_size/2**20,batch_ms_per_image=1000*np.mean(times)/len(x),unfrozen_layers=layers),f'logs/{ident}_training.json')
    # Free phase checkpoints only after final weights and all predictions are saved.
    for p in (ck1,ck2):
        if p.exists(): p.unlink()
    # Save diagnostic metrics immediately after each completed fold, so a Kaggle
    # interruption cannot erase all available results. Final ensemble CIs follow all folds.
    inc=[]
    for target in ['outer_cv',*targets]:
        f=load_pred(name,k,variant,target)
        inc.append(dict(model=name,variant=variant,fold=k,dataset=target,**metrics(f.y,f.prob)))
        if target=='mura':
            st=study_pool(f); inc.append(dict(model=name,variant=variant,fold=k,dataset='mura_study',**metrics(st.y,st.prob)))
    csv(pd.DataFrame(inc),f'results/{ident}_incremental_metrics.csv')
    js(dict(fingerprint=fingerprint,artifact_sha256={str(p.relative_to(OUT)):sha(p) for p in expected},finished=True),f'logs/{ident}_complete.json')
    print('SAVED AND VERIFIED:',ident,flush=True)
    del model,base; keras.backend.clear_session(); gc.collect()

def pred_frame(df,p,name,fold,variant,split):
    cols=['path','y','source','task','patient_id','study_id','anatomy','group_id']
    return df[cols].assign(prob=p,model=name,fold=fold,variant=variant,split=split)

# ------------------- DIAGNOSTIC METRICS AND CALIBRATION -------------------
def ratio(a,b): return float(a/b) if b else np.nan

def metrics(y,p,t=.5,w=None):
    y=np.asarray(y,int); p=np.asarray(p,float); pred=(p>=t).astype(int)
    if w is None: w=np.ones(len(y),float)
    else: w=np.asarray(w,float)
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1],sample_weight=w).ravel()
    sen=ratio(tp,tp+fn); spe=ratio(tn,tn+fp)
    mccden=np.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))
    auc=roc_auc_score(y,p,sample_weight=w) if (tp+fn)>0 and (tn+fp)>0 else np.nan
    ap=average_precision_score(y,p,sample_weight=w) if (tp+fn)>0 and (tn+fp)>0 else np.nan
    return dict(N=float(w.sum()),TP=tp,TN=tn,FP=fp,FN=fn,accuracy=ratio(tp+tn,w.sum()),sensitivity=sen,specificity=spe,precision=ratio(tp,tp+fp),NPV=ratio(tn,tn+fn),F1=ratio(2*tp,2*tp+fp+fn),FNR=ratio(fn,tp+fn),balanced_accuracy=(sen+spe)/2,MCC=ratio(tp*tn-fp*fn,mccden) if mccden else 0.,AUROC=auc,average_precision=ap,Brier=float(np.average((p-y)**2,weights=w)),threshold=t)

def calibration_summary(y,p):
    y=np.asarray(y,int); p=np.asarray(p,float); b=np.minimum((p*10).astype(int),9)
    return dict(Brier=float(np.mean((p-y)**2)),ECE_10=float(sum(np.mean(b==i)*abs(np.mean(p[b==i])-np.mean(y[b==i])) for i in range(10) if (b==i).any())))

def fit_calibrator(y,p):
    x=logit(np.clip(p,1e-6,1-1e-6)).reshape(-1,1)
    lr=LogisticRegression(C=1.0,solver='lbfgs').fit(x,y)
    # A negative slope reverses ranking and would change the comparison; do not use it.
    a=float(lr.coef_[0,0]); b=float(lr.intercept_[0])
    return (a,b) if a>0 else (1.,0.)
def calibrate(p,ab): return expit(ab[0]*logit(np.clip(p,1e-6,1-1e-6))+ab[1])
def thresholds(y,p):
    fpr,tpr,t=roc_curve(y,p,drop_intermediate=False); valid=np.isfinite(t)&(t>=0)&(t<=1)
    fpr,tpr,t=fpr[valid],tpr[valid],t[valid]
    out={'fixed_0.5':.5,'youden':float(t[np.argmax(tpr-fpr)])}
    for target in [.90,.95]:
        v=t[tpr>=target]; out[f'sensitivity_{int(100*target)}']=float(v.max()) if len(v) else 0.
    return out

def load_pred(name,k,variant,target):
    return pd.read_csv(OUT/'predictions'/f'{variant}_{name}_fold{k}_{target}.csv',keep_default_na=False)
def ensemble(name,variant,target):
    fs=[load_pred(name,k,variant,target) for k in range(1,K+1)]
    f=fs[0].copy()
    for g in fs[1:]: assert f.path.equals(g.path) and f.y.equals(g.y)
    f['prob']=np.mean([g.prob.to_numpy(float) for g in fs],axis=0); f['fold']='ensemble'; return f

def study_pool(df):
    # Mean across all retained study images; original MURA labels are study-level.
    if (df.groupby('study_id').y.nunique()>1).any(): raise RuntimeError('Inconsistent MURA study labels')
    f=df.groupby('study_id',as_index=False).agg(y=('y','first'),prob=('prob','mean'),patient_id=('patient_id','first'),group_id=('group_id','first'),anatomy=('anatomy','first'))
    f['path']=f.study_id; return f

# Bootstrap uses group IDs, which combine patient/study IDs and suspected duplicates.
# For unknown patient IDs, group-bootstrap cannot guarantee patient-level uncertainty.
def cluster_indices(groups): return np.unique(np.asarray(groups,str),return_inverse=True)[1]
def boot_weights(inv,rng):
    n=inv.max()+1; return np.bincount(rng.integers(n,size=n),minlength=n)[inv]

def fast_auc_factory(y,p):
    y=np.asarray(y,int); p=np.asarray(p,float); order=np.argsort(p,kind='mergesort'); sy=y[order]
    starts=np.r_[0,np.flatnonzero(np.diff(p[order])!=0)+1]
    def calc(w):
        w=np.asarray(w)[order]; a=np.add.reduceat(w*sy,starts); b=np.add.reduceat(w*(1-sy),starts); den=a.sum()*b.sum()
        return float(np.sum(a*(np.cumsum(b)-.5*b))/den) if den else np.nan
    return calc

def bootstrap_metrics(df,p,t,seed):
    y=df.y.to_numpy(int); inv=cluster_indices(df.group_id); rng=np.random.default_rng(seed)
    auc_calc=fast_auc_factory(y,p); pred=np.asarray(p)>=t; p=np.asarray(p,float)
    # Weighted confusion counts and AUC, avoid repeated expensive sklearn calls.
    vals=[]
    for _ in range(BOOT):
        w=boot_weights(inv,rng); tp=w[(y==1)&pred].sum(); tn=w[(y==0)&~pred].sum(); fp=w[(y==0)&pred].sum(); fn=w[(y==1)&~pred].sum()
        if tp+fn==0 or tn+fp==0: continue
        vals.append([auc_calc(w),ratio(tp,tp+fn),ratio(tn,tn+fp),ratio(tp,tp+fp),ratio(tn,tn+fn),ratio(2*tp,2*tp+fp+fn),ratio(tp+tn,w.sum())])
    if len(vals)<.8*BOOT: warnings.warn('Many bootstrap samples lacked both classes')
    a=np.asarray(vals).reshape(-1,7); result={'bootstrap_valid':len(a),'bootstrap_groups':int(inv.max()+1)}
    for i,key in enumerate(['AUROC','sensitivity','specificity','precision','NPV','F1','accuracy']):
        z=a[:,i]; z=z[np.isfinite(z)]; result[key+'_CI_low'],result[key+'_CI_high']=np.percentile(z,[2.5,97.5]) if len(z) else (np.nan,np.nan)
    return result

def holm(p):
    p=np.asarray(p,float); order=np.argsort(p); out=np.empty(len(p)); out[order]=np.minimum(1,np.maximum.accumulate(p[order]*(len(p)-np.arange(len(p))))); return out

def paired_stats(frames,target):
    names=list(frames); ref=frames[names[0]]; y=ref.y.to_numpy(int); inv=cluster_indices(ref.group_id)
    for f in frames.values(): assert f.path.equals(ref.path) and f.y.equals(ref.y) and f.group_id.equals(ref.group_id)
    aucs=[fast_auc_factory(y,frames[n].prob.to_numpy(float)) for n in names]
    obs=np.array([a(np.ones(len(y))) for a in aucs]); rng=np.random.default_rng(seed_value('paired',target)); sims=[]
    for _ in range(PAIR_BOOT):
        w=boot_weights(inv,rng); a=[fn(w) for fn in aucs]
        if np.isfinite(a).all(): sims.append(a)
    if not sims: raise RuntimeError('No valid bootstrap replicates')
    sims=np.asarray(sims); rows=[]
    for i,j in itertools.combinations(range(len(names)),2):
        d=obs[i]-obs[j]; ds=sims[:,i]-sims[:,j]; lo,hi=np.percentile(ds,[2.5,97.5])
        # Centered bootstrap approximate two-sided test of H0: delta AUROC = 0.
        p=(1+np.sum(np.abs(ds-d)>=abs(d)))/(len(ds)+1)
        rows.append(dict(dataset=target,A=names[i],B=names[j],AUC_A=obs[i],AUC_B=obs[j],delta_AUC=d,CI_low=lo,CI_high=hi,p_raw=p,bootstrap_valid=len(ds),clusters=int(inv.max()+1),method='paired centered cluster bootstrap (approximate)'))
    f=pd.DataFrame(rows); f['p_Holm_within_dataset']=holm(f.p_raw); return f

# ----------------------- FIGURES / ERROR ANALYSIS -----------------------
def plots(frames,target):
    fig,ax=plt.subplots(figsize=(6.8,5.3)); fig2,ax2=plt.subplots(figsize=(6.8,5.3)); fig3,ax3=plt.subplots(figsize=(6.8,5.3))
    for name,f in frames.items():
        y=f.y.to_numpy(int); p=f.prob.to_numpy(float); fp,tp,_=roc_curve(y,p); pr,re,_=precision_recall_curve(y,p)
        ax.plot(fp,tp,label=f'{name} ({roc_auc_score(y,p):.3f})'); ax2.plot(re,pr,label=f'{name} ({average_precision_score(y,p):.3f})')
        q=f.calibrated_prob.to_numpy(float) if 'calibrated_prob' in f else p
        ix=np.minimum((q*10).astype(int),9); xp=[]; yp=[]
        for b in range(10):
            if (ix==b).any(): xp.append(q[ix==b].mean()); yp.append(y[ix==b].mean())
        ax3.plot(xp,yp,'o-',label=name)
    ax.plot([0,1],[0,1],'k--',alpha=.5); ax2.axhline(y.mean(),linestyle='--',color='gray',label='prevalence'); ax3.plot([0,1],[0,1],'k--',alpha=.5)
    for ff,aa,typ,xl,yl in [(fig,ax,'ROC','False-positive rate','Sensitivity'),(fig2,ax2,'PR','Sensitivity','Precision'),(fig3,ax3,'calibration','Mean predicted score','Observed positive proportion')]:
        
        if typ=='calibration' and target.startswith('mura'):
            plt.close(ff); continue
        aa.set(xlim=(0,1),ylim=(0,1.02),xlabel=xl,ylabel=yl,title=target.replace('_',' ')); aa.legend(fontsize=8); ff.tight_layout(); ff.savefig(OUT/'figures'/f'{target}_{typ}.png',dpi=300); plt.close(ff)

def confusion_plot(y,p,t,name,target):
    cm=confusion_matrix(y,p>=t,labels=[0,1]); fig,ax=plt.subplots(figsize=(4.2,3.7)); ax.imshow(cm,cmap='Blues'); ax.set(xticks=[0,1],yticks=[0,1],xticklabels=['Negative','Positive'],yticklabels=['Negative','Positive'],xlabel='Predicted',ylabel='Reference',title=f'{name} | {target}')
    for i,j in itertools.product(range(2),repeat=2): ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else 'black')
    fig.tight_layout(); fig.savefig(OUT/'figures'/f'{target}_{name}_CM.png',dpi=300); plt.close(fig)


# --------------------------- REPORT GENERATION ---------------------------
def report(folds,cal,targets,variants):
    main_rows=[]; fold_rows=[]; thresh_rows=[]; pair_rows=[]; subgroup=[]; error_rows=[]; selection_rows=[]; all_frames={}; gap_rows=[]; cal_rows=[]; calibration_rules=[]; all_errors=[]
    for variant,names in variants.items():
        for name in names:
            oof=pd.concat([load_pred(name,k,variant,'outer_cv') for k in range(1,K+1)],ignore_index=True)
            assert not oof.path.duplicated().any(); csv(oof,f'predictions/{variant}_{name}_OOF.csv')
            for k,g in oof.groupby('fold'):
                fold_rows.append(dict(variant=variant,model=name,fold=k,dataset='outer_cv',**metrics(g.y,g.prob)))
                if name not in ['CNN','ALEXNET']:
                    for stage in ['frozen','fine_tuned']:
                        z=load_pred(name,k,variant,stage+'_outer'); selection_rows.append(dict(variant=variant,model=name,fold=k,stage=stage,**metrics(z.y,z.prob)))
            cp=ensemble(name,variant,'calibration'); ab=fit_calibrator(cp.y.to_numpy(),cp.prob.to_numpy()); calp=calibrate(cp.prob.to_numpy(),ab); ts=thresholds(cp.y,calp)
            js(dict(slope=ab[0],intercept=ab[1],thresholds=ts,calibration_n=len(cp),positive='fracture',note='calibration cohort reserved before training'),f'logs/{variant}_{name}_calibration.json')
            cp['calibrated_prob']=calp
            csv(cp,f'predictions/{variant}_{name}_calibration_ensemble.csv')
            for rule,t in ts.items():
                calibration_rules.append(dict(variant=variant,model=name,rule=rule,**metrics(cp.y,calp,t)))
            for score,p0 in [('raw',cp.prob),('calibrated',calp)]:
                cal_rows.append(dict(variant=variant,model=name,dataset='calibration',score=score,N=len(cp),**calibration_summary(cp.y,p0)))
            # Compare best *outer* CV fold only as a retrospective sensitivity analysis, never as primary.
            best=int(max(range(1,K+1),key=lambda k:roc_auc_score(oof[oof.fold==k].y,oof[oof.fold==k].prob)))
            for target,df in targets.items():
                if target=='calibration': continue
                for k in range(1,K+1):
                    z=load_pred(name,k,variant,target); fold_rows.append(dict(variant=variant,model=name,fold=k,dataset=target,**metrics(z.y,z.prob)))
                    if target=='mura':
                        st=study_pool(z); fold_rows.append(dict(variant=variant,model=name,fold=k,dataset='mura_study',**metrics(st.y,st.prob)))
                f=ensemble(name,variant,target); f['calibrated_prob']=f.prob if target=='mura' else calibrate(f.prob.to_numpy(float),ab); f['pred_0_5']=(f.prob>=.5).astype(int); f['pred_sensitivity_90']=(f.calibrated_prob>=ts['sensitivity_90']).astype(int) if target!='mura' else np.nan
                evaluations={target:f}
                if target=='mura':
                    st=study_pool(f); st['calibrated_prob']=st.prob # do not transfer fracture calibration to abnormality
                    evaluations['mura_study']=st
                    if MURA_FRACTURE_CSV:
                        md=pd.read_csv(MURA_FRACTURE_CSV,dtype={'study_id':str})
                        if md.study_id.duplicated().any(): raise ValueError('Duplicate MURA fracture study IDs')
                        if not set(md.fracture.dropna().unique()).issubset({0,1}): raise ValueError('MURA fracture labels must be 0/1 or missing')
                        z=st.drop(columns='y').merge(md[['study_id','fracture']].dropna(),on='study_id',how='inner').rename(columns={'fracture':'y'}); both(z,'annotated MURA'); z['calibrated_prob']=calibrate(z.prob.to_numpy(),ab); evaluations['mura_fracture_study']=z
                for label,z in evaluations.items():
                    all_frames.setdefault((variant,label),{})[name]=z
                    csv(z,f'predictions/{variant}_{name}_{label}_ensemble.csv')
                    y=z.y.to_numpy(int); p=z.prob.to_numpy(float); q=z.calibrated_prob.to_numpy(float)
                    row=dict(variant=variant,model=name,dataset=label,strategy='ensemble_raw_0.5',**metrics(y,p))
                    row.update(bootstrap_metrics(z,p,.5,seed_value(name,variant,label))); main_rows.append(row)
                    if label not in ['mura','mura_study']:
                        for score,p0 in [('raw',p),('calibrated',q)]:
                            cal_rows.append(dict(variant=variant,model=name,dataset=label,score=score,N=len(z),**calibration_summary(y,p0)))
                        for rule,t in ts.items():
                            rr=dict(variant=variant,model=name,dataset=label,strategy='calibrated_'+rule,**metrics(y,q,t))
                            if rule=='sensitivity_90': rr.update(bootstrap_metrics(z,q,t,seed_value(name,variant,label,'90')))
                            thresh_rows.append(rr)
                            if variant=='full' and rule in ['sensitivity_90','sensitivity_95']:
                                for r in z[(z.y==1)&(q<t)].to_dict('records'):
                                    all_errors.append(dict(model=name,dataset=label,rule=rule,threshold=t,path=r['path'],prob=r['prob'],calibrated_prob=r['calibrated_prob'],anatomy=r['anatomy'],review='unreviewed'))
                    if variant=='full':
                        confusion_plot(y,p,.5,name,label)
                        # For multi-region FracAtlas annotations, membership can overlap.
                        regions=sorted(set(v for a in z.anatomy.astype(str) for v in a.split('|'))-{'','unknown'})
                        for region in regions:
                            sub=z[z.anatomy.astype(str).map(lambda a:region in a.split('|'))]
                            if len(sub): subgroup.append(dict(model=name,dataset=label,region=region,**metrics(sub.y,sub.prob)))
                        if label in ['internal_test','fracatlas','fresh_external','mura_fracture_study']:
                            for rr in z[z.y.eq(1)&z.prob.lt(.5)].to_dict('records'): error_rows.append(dict(model=name,dataset=label,path=rr['path'],prob=rr['prob'],anatomy=rr['anatomy'],review='unreviewed; cause cannot be inferred automatically'))
                b=load_pred(name,best,variant,target); selection_rows.append(dict(variant=variant,model=name,fold=best,stage='retrospective_best_outer_fold',dataset=target,**metrics(b.y,b.prob)))
    for (variant,label),frames in all_frames.items():
        if variant=='full':
            plots(frames,label)
            if len(frames)>1 and label not in ['mura','mura_fracture_study']:
                pair_rows.append(paired_stats(frames,label))
    f=pd.DataFrame(fold_rows); csv(f,'results/fold_metrics.csv')
    cols=['accuracy','sensitivity','specificity','precision','F1','MCC','AUROC','average_precision','FNR']
    summary=f.groupby(['variant','model','dataset'])[cols].agg(['mean','std']).reset_index(); summary.columns=['_'.join(c).strip('_') for c in summary.columns]; csv(summary,'results/fold_mean_sd.csv')
    main=pd.DataFrame(main_rows); csv(main,'results/ensemble_diagnostic_metrics_CI.csv'); csv(pd.DataFrame(thresh_rows),'results/calibration_thresholds.csv'); csv(pd.DataFrame(selection_rows),'results/frozen_finetuned_and_best_fold.csv'); csv(pd.DataFrame(subgroup),'results/anatomical_subgroups.csv'); csv(pd.DataFrame(error_rows),'results/false_negative_cases.csv')
    csv(pd.DataFrame(cal_rows),'results/calibration_quality.csv')
    csv(pd.DataFrame(calibration_rules),'results/development_threshold_operating_points.csv')
    csv(pd.DataFrame(all_errors,columns=['model','dataset','rule','threshold','path','prob','calibrated_prob','anatomy','review']),'results/false_negatives_sensitivity_thresholds.csv')
    if pair_rows:
        p=pd.concat(pair_rows,ignore_index=True); p['p_Holm_all_reported_tests']=holm(p.p_raw); csv(p,'results/paired_AUC_statistics.csv')
    # Same ensemble, different datasets: descriptive discrimination gap, not a causal inference.
    for (variant,label),frames in all_frames.items():
        if label not in ['fracatlas','fresh_external']: continue
        for name,z in frames.items():
            a=all_frames[(variant,'internal_test')][name]; aa=roc_auc_score(a.y,a.prob); bb=roc_auc_score(z.y,z.prob)
            gap_rows.append(dict(variant=variant,model=name,external=label,internal_AUROC=aa,external_AUROC=bb,external_minus_internal=bb-aa))
    csv(pd.DataFrame(gap_rows),'results/generalization_gap.csv')
    if RUN_ABLATION:
        subset=main[main.model.isin(variants.get('minimal',[])) & main.dataset.isin(['internal_test','fracatlas'])]
        csv(subset,'results/preprocessing_ablation.csv')
    logs=[json.loads((OUT/'logs'/f'{v}_{n}_fold{k}_training.json').read_text()) for v,ns in variants.items() for n in ns for k in range(1,K+1)]; csv(pd.DataFrame(logs),'results/efficiency_and_training.csv')
    print(main.loc[main.variant.eq('full'),['model','dataset','AUROC','sensitivity','specificity','F1','FNR']].to_string(index=False),flush=True)
    js(dict(core_statistics_complete=True,occlusion_requested=RUN_OCCLUSION,occlusion_complete=False),'logs/report_status.json')
    return main

# -------------------- FRACATLAS REFERENCE STANDARD --------------------
def fracatlas_metadata(rows,root):
    p=root.parent/'dataset.csv'
    if not p.exists(): raise RuntimeError(f'Official FracAtlas dataset.csv required: {p}')
    md=pd.read_csv(p); md.columns=[str(c).strip().lower() for c in md.columns]
    if not {'image_id','fractured'}.issubset(md.columns): raise RuntimeError(f'Unexpected FracAtlas metadata: {list(md.columns)}')
    md['key']=md.image_id.astype(str).map(lambda x:Path(x).stem.lower());
    if md.key.duplicated().any(): raise RuntimeError('Duplicate metadata IDs; inspect dataset.csv')
    lookup=md.set_index('key'); accepted=[]; rejected=[]; seen=set()
    for r in rows:
        key=Path(r['path']).stem.lower()
        if key not in lookup.index: rejected.append(dict(r,reason='not_in_official_metadata')); continue
        q=lookup.loc[key]; seen.add(key)
        if q.fractured not in [0,1] or int(q.fractured)!=r['y']: rejected.append(dict(r,reason='folder_label_disagrees_with_metadata')); continue
        r=dict(r); r['anatomy']='|'.join(c for c in ['hand','leg','hip','shoulder'] if c in q.index and q[c]==1) or 'unknown'; accepted.append(r)
    csv(pd.DataFrame(rejected),'audit/fracatlas_metadata_rejected.csv'); csv(md[~md.key.isin(seen)],'audit/fracatlas_metadata_missing_images.csv')
    js(dict(metadata_rows=len(md),metadata_fractures=int((md.fractured==1).sum()),discovered=len(rows),accepted=len(accepted),rejected=len(rejected)),'audit/fracatlas_metadata_summary.json')
    return accepted

def preflight():
    # Exercise both frozen and fine-tuned restoration for EfficientNet and ViT
    # before resuming real training. No dataset/test predictions are used.
    for name in MODELS:
        keras.backend.clear_session(); keras.utils.set_random_seed(SEED); model,base=create_model(name)
        s=size_for(name); rng=np.random.default_rng(42); x=rng.uniform(0,255,size=(2,s,s,3)).astype('float32'); y=np.array([[0.],[1.]],'float32')
        p=np.asarray(model(x,training=False)); assert p.shape==(2,1) and np.isfinite(p).all()
        assert np.allclose(p,np.asarray(model(x,training=False)),atol=1e-6)
        if name in ['EFFNET','VIT']:
            stages={}
            for stage in ['frozen','fine_tuned']:
                if stage=='fine_tuned': layers=fine_tune(base,name)
                compile_model(model,name,HEAD_LR if stage=='frozen' else (VIT_FINE_LR if name=='VIT' else CNN_FINE_LR))
                model.train_on_batch(x,y)
                a=np.asarray(model(x,training=False)); ck=OUT/'logs'/f'preflight_{name.lower()}_{stage}.weights.h5'; atomic_weights(model,ck)
                del model,base; keras.backend.clear_session(); gc.collect()
                model,base=create_model(name,pretrained=False)
                if stage=='fine_tuned': fine_tune(base,name)
                model.load_weights(ck); b=np.asarray(model(x,training=False)); diff=float(np.max(np.abs(a-b)))
                stages[stage]=dict(max_abs_difference=diff,passed=bool(np.allclose(a,b,atol=1e-5,rtol=1e-5)))
                js(stages,f'logs/preflight_{name.lower()}_checkpoint.json')
                if not stages[stage]['passed']: raise RuntimeError(f'{name} {stage} preflight checkpoint mismatch: {diff}')
                ck.unlink(); print(f'PREFLIGHT CHECKPOINT PASS: {name} {stage} max_diff={diff:.8g}',flush=True)
            js(dict(unfrozen_layers=layers,stages=stages),f'logs/preflight_{name.lower()}.json')
        print('PREFLIGHT PASS:',name,model.count_params(),flush=True); del model,base; keras.backend.clear_session(); gc.collect()

def read_saved_manifest(path):
    d=pd.read_csv(path,keep_default_na=False,dtype={'path':str,'sha256':str,'pixel_sha256':str,'patient_id':str,'study_id':str,'group_id':str,'duplicate_id':str})
    for col in ['eligible']:
        if d[col].dtype!=bool:
            values=d[col].astype(str).str.lower()
            if not values.isin(['true','false']).all(): raise ValueError('Invalid eligibility column: '+str(path))
            d[col]=values.eq('true')
    d['y']=d.y.astype(int)
    if not d.path.is_unique: raise ValueError('Repeated path: '+str(path))
    return d

def read_pair_adjudications():
    if not PAIR_REVIEW_CSV: return {}
    r=pd.read_csv(PAIR_REVIEW_CSV,keep_default_na=False,dtype=str)
    out={}
    for row in r.to_dict('records'):
        decision=row['decision'].strip().lower()
        if not decision or decision=='uncertain': continue
        if decision not in ('same_acquisition','different'): raise ValueError('Bad review decision: '+decision)
        if not row.get('review_notes','').strip(): raise ValueError('Document evidence in review_notes for every decision')
        key=tuple(sorted((row['path_a'],row['path_b'])))
        if key in out and out[key]!=decision: raise ValueError('Conflicting review: '+str(key))
        out[key]=decision
    return out

def candidate_edges(grouped,cand):
    clean=grouped[grouped.eligible].copy()
    rep=clean.set_index('duplicate_id').path.to_dict()
    alias=grouped.set_index('path').duplicate_id.map(rep).to_dict()
    if not set(cand.path_a).issubset(alias) or not set(cand.path_b).issubset(alias): raise ValueError('Candidate file contains unknown paths')
    c=cand[cand.action.eq('unresolved_screening_candidate')].copy()
    c['a']=c.path_a.map(alias); c['b']=c.path_b.map(alias)
    c=c.dropna(subset=['a','b']); c=c[c.a.ne(c.b)].copy()
    a=c.a.to_numpy(str); b=c.b.to_numpy(str)
    c['path_low']=np.where(a<=b,a,b); c['path_high']=np.where(a<=b,b,a)
    c['filename_candidate']=c.reason.str.contains('filename',case=False,na=False)
    c['ncc']=pd.to_numeric(c.ncc,errors='coerce'); c['mae']=pd.to_numeric(c.mae,errors='coerce')
    c['high_visual']=(c.ncc>=.95)&(c.mae<=.08)
    c['priority_score']=2*c.filename_candidate.astype(int)+c.high_visual.astype(int)
    keys=['path_low','path_high']
    best=c.sort_values(['priority_score','ncc','mae'],ascending=[False,False,True]).drop_duplicates(keys)[keys+['ncc','mae']]
    edge=c.groupby(keys,as_index=False).agg(raw_records=('reason','size'),filename_candidate=('filename_candidate','max'),high_visual=('high_visual','max')).merge(best,on=keys,how='left',validate='one_to_one')
    review=read_pair_adjudications(); known=set(map(tuple,edge[keys].to_numpy()))
    if set(review)-known: raise ValueError('Review contains pairs not in the complete representative candidate list')
    edge['decision']=[review.get((a,b),'unresolved') for a,b in edge[keys].itertuples(index=False,name=None)]
    edge['same_label']=edge.path_low.map(clean.set_index('path').y).eq(edge.path_high.map(clean.set_index('path').y))
    return edge

def grouped_policy(clean,edge,policy):
    clean=clean.reset_index(drop=True).copy(); u=UnionFind(len(clean))
    for _,g in clean.groupby('group_id'):
        ids=g.index.to_list()
        for j in ids[1:]: u.union(ids[0],j)
    lookup={p:i for i,p in enumerate(clean.path)}
    allowed=edge.decision.ne('different')
    if policy=='existing': use=edge.decision.eq('same_acquisition')
    elif policy=='filename': use=allowed & (edge.filename_candidate | edge.decision.eq('same_acquisition'))
    elif policy=='filename_visual': use=allowed & (edge.filename_candidate | edge.high_visual | edge.decision.eq('same_acquisition'))
    elif policy=='all_candidates': use=allowed
    else: raise ValueError(policy)
    for a,b in edge.loc[use,['path_low','path_high']].itertuples(index=False,name=None): u.union(lookup[a],lookup[b])
    clean['group_id']=[f'G43_{u.find(i):06d}' for i in range(len(clean))]
    g=clean.groupby('group_id').agg(N=('y','size'),positive=('y','sum'),sources=('source','nunique')).reset_index().sort_values('N',ascending=False)
    m=clean.set_index('path').group_id
    separate=edge.path_low.map(m).ne(edge.path_high.map(m))
    row=dict(policy=policy,N=len(clean),groups=len(g),largest_group=int(g.N.max()),largest_group_fraction=float(g.N.max()/len(clean)),mixed_label_groups=int(((g.positive>0)&(g.positive<g.N)).sum()),screening_edges_used=int(use.sum()),unresolved_edges_between_groups=int((separate&allowed).sum()),group_size_guard_pass=bool(g.N.max()/len(clean)<=MAX_GROUP_FRACTION))
    return clean,g,row

def bridge_quarantine(clean, edges):
    """Keep G3 groups intact among retained members. Cover inter-group unresolved
    edges by excluding representatives, never by declaring them different.
    Selection depends only on graph degree and deterministic path tie-breaks.
    This is a greedy vertex cover, not necessarily minimum.
    """
    m=clean.set_index('path').group_id
    allowed=edges.decision.ne('different')
    bridges=edges[allowed & edges.path_low.map(m).ne(edges.path_high.map(m))].copy()
    if bridges.decision.eq('same_acquisition').any():
        raise RuntimeError('Confirmed same-acquisition edge crosses base groups')
    remaining=set(bridges[['path_low','path_high']].itertuples(index=False,name=None))
    removed=[]
    from collections import Counter
    while remaining:
        degree=Counter(x for e in remaining for x in e)
        v=min(degree,key=lambda x:(-degree[x],hashlib.sha256(x.encode()).hexdigest(),x))
        removed.append(dict(path=v,covered_edges=int(degree[v]),step=len(removed)+1))
        remaining={e for e in remaining if v not in e}
    q=pd.DataFrame(removed,columns=['path','covered_edges','step'])
    q=q.merge(clean[['path','y','source','group_id','duplicate_id']],on='path',how='left',validate='one_to_one')
    excluded=set(q.path)
    kept=clean[~clean.path.isin(excluded)].copy().reset_index(drop=True)
    bridges['quarantined_a']=bridges.path_low.isin(excluded)
    bridges['quarantined_b']=bridges.path_high.isin(excluded)
    assert (bridges.quarantined_a | bridges.quarantined_b).all()
    assert len(q)<=len(bridges)
    # Independently verify every screened edge with both endpoints retained.
    m=kept.set_index('path').group_id
    remaining_edges=edges[allowed & edges.path_low.isin(m.index) & edges.path_high.isin(m.index)]
    assert remaining_edges.path_low.map(m).eq(remaining_edges.path_high.map(m)).all()
    return kept,q,bridges

def load_v42_audit():
    if SOURCE_AUDIT.resolve()==OUT.resolve(): raise RuntimeError('Use a separate V4.5 output directory')
    a=SOURCE_AUDIT/'audit'; r=SOURCE_AUDIT/'results'
    if METADATA_CSV or REVIEW_CSV or FRESH_EXTERNAL: raise RuntimeError('New metadata or external cohorts require a fresh V4.2 audit first; this version reuses a fixed audit')
    grouped=read_saved_manifest(a/'internal_manifest.csv')
    flow=pd.read_csv(r/'dataset_flow.csv')
    external={}
    full_ext={}
    for name in flow.dataset:
        if name=='internal': continue
        full_ext[name]=read_saved_manifest(a/f'{name}_audit.csv')
        external[name]=full_ext[name][full_ext[name].eligible].reset_index(drop=True)
    previous=json.loads((a/'audit_status.json').read_text())
    actual=audit_signature(grouped,external)
    if actual!=previous['audit_sha256']: raise RuntimeError('V4.2 manifest signature differs from saved audit. Recreate the original audit rather than bypass verification.')
    for name,d in [('internal',grouped),*full_ext.items()]:
        for p,h in d[['path','sha256']].itertuples(index=False,name=None):
            if not Path(p).is_file(): raise FileNotFoundError(p)
            if VERIFY_SOURCE_BYTES and sha(p)!=h: raise RuntimeError('Source file changed: '+p)
        print('Verified saved manifest:',name,len(d),'byte checks:',VERIFY_SOURCE_BYTES,flush=True)
    check=pd.read_csv(a/'exact_duplicate_sample_verification.csv')
    if len(check)==0 or not check.pass_check.eq(True).all(): raise RuntimeError('Exact-copy verification not passed')
    for p in a.glob('*.csv'):
        if not p.name.startswith('fold'): shutil.copy2(p,OUT/'audit'/p.name)
    cand=pd.read_csv(a/'internal_candidate_pairs.csv',low_memory=False)
    return grouped,external,flow,cand,actual

def rebuild_source_audit():
    global OUT
    destination=OUT
    OUT=SOURCE_AUDIT
    try:
        for d in DIRS: (OUT/d).mkdir(parents=True,exist_ok=True)
        print('Rebuilding V4.2 audit from original mounted datasets. No model training yet.',flush=True)
        orig,mr,mura,frac=resolve_paths(); print('Dataset paths:',orig,mr,mura,frac,sep='\n',flush=True)
        rows=scan_binary(orig,'original')+scan_binary(mr,'multiregion'); rows_df=apply_metadata(pd.DataFrame(rows)); rows=rows_df.to_dict('records')
        internal,bad,ih,id_=audit_images(rows); both(internal,'internal'); csv(bad,'audit/internal_unreadable.csv'); print('Internal decoded:',len(internal),flush=True)
        grouped=audit_groups(internal,ih,id_); csv(grouped,'audit/internal_manifest.csv'); exact_copy_diagnostics(grouped); clean=grouped[grouped.eligible].reset_index(drop=True); both(clean,'deduplicated internal')
        # Cross-check against full decoded internal pool, including excluded variants and internal test candidates.
        extrows={'fracatlas':fracatlas_metadata(scan_binary(frac,'fracatlas'),frac),'mura':scan_mura(mura)}
        if FRESH_EXTERNAL: extrows['fresh_external']=scan_binary(Path(FRESH_EXTERNAL),'fresh_external')
        external={}; counts=[]
        for name,rs in extrows.items():
            if not rs: raise RuntimeError('Empty external dataset '+name)
            d,b,h,dh=audit_images(rs); csv(b,f'audit/{name}_unreadable.csv'); both(d,name)
            external[name]=external_audit(d,h,dh,internal,ih,id_,name); both(external[name],'clean '+name)
            counts.append(dict(dataset=name,discovered=len(rs),decoded=len(d),eligible=len(external[name]),positive=int(external[name].y.sum()),negative=int((external[name].y==0).sum()),known_patient_ids=int(external[name].patient_id.ne('').sum())))
        counts.append(dict(dataset='internal',discovered=len(rows),decoded=len(internal),eligible=len(clean),positive=int(clean.y.sum()),negative=int((clean.y==0).sum()),known_patient_ids=int(clean.patient_id.ne('').sum())))
        csv(pd.DataFrame(counts),'results/dataset_flow.csv')
        print(pd.DataFrame(counts).to_string(index=False),flush=True)
        retention=len(clean)/len(internal); largest=clean.groupby('group_id').size().max()/len(clean)
        print(f'Internal exact-dedup retention={retention:.2%}; largest retained group={largest:.2%}',flush=True)
        audit_thumb.cache_clear()
        approval=audit_signature(grouped,external)
        js(dict(audit_sha256=approval,retention=retention,largest_group_fraction=largest,audit_only=True),'audit/audit_status.json')
        if approval!=EXPECTED_SOURCE_SHA256:
            raise RuntimeError('Rebuilt source audit differs from reviewed SHA256. Restore original audit bundle; do not auto-approve changed data.')
    finally:
        OUT=destination

def source_audit_ready(root):
    return all((root/p).is_file() for p in ['audit/audit_status.json','audit/internal_manifest.csv','audit/internal_candidate_pairs.csv','audit/exact_duplicate_sample_verification.csv','audit/fracatlas_audit.csv','audit/mura_audit.csv','results/dataset_flow.csv'])

def ensure_source_audit():
    global SOURCE_AUDIT
    if source_audit_ready(SOURCE_AUDIT): return
    if AUDIT_RESTORE_ROOT:
        candidates=[Path(AUDIT_RESTORE_ROOT)]
    else:
        candidates=[p.parent.parent for p in INPUT.rglob('audit_status.json') if p.parent.name=='audit'] if INPUT.exists() else []
    valid=[]
    for p in candidates:
        if source_audit_ready(p):
            try:
                if json.loads((p/'audit/audit_status.json').read_text()).get('audit_sha256')==EXPECTED_SOURCE_SHA256: valid.append(p)
            except (OSError,ValueError): pass
    if valid:
        SOURCE_AUDIT=sorted(set(valid))[0]; print('Using mounted approved V4.2 audit:',SOURCE_AUDIT,flush=True); return
    if AUDIT_RESTORE_ROOT: raise RuntimeError('Configured audit restore path is incomplete or not the reviewed V4.2 audit')
    bundles=sorted(INPUT.rglob('fracture_v42_audit_bundle.zip')) if INPUT.exists() else []
    if bundles:
        import zipfile
        with zipfile.ZipFile(bundles[0]) as z:
            for n in z.namelist():
                path=Path(n)
                if path.is_absolute() or '..' in path.parts or not path.parts or path.parts[0] not in ['audit','results']:
                    raise RuntimeError('Unexpected audit ZIP member: '+n)
            z.extractall(SOURCE_AUDIT)
        if source_audit_ready(SOURCE_AUDIT):
            print('Restored V4.2 source audit ZIP:',bundles[0],flush=True); return
        raise RuntimeError('Mounted source audit ZIP is incomplete')
    if not AUTO_REBUILD_AUDIT: raise RuntimeError('V4.2 audit missing; mount approved audit bundle or enable rebuild')
    rebuild_source_audit()

def save_source_audit_bundle():
    import zipfile
    dest=OUT.parent/'fracture_v42_audit_bundle.zip'; tmp=dest.with_suffix('.tmp.zip')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted((SOURCE_AUDIT/'audit').glob('*')):
            if p.is_file() and p.suffix in ['.csv','.json'] and not p.name.startswith('fold'):
                z.write(p,p.relative_to(SOURCE_AUDIT))
        p=SOURCE_AUDIT/'results'/'dataset_flow.csv'; z.write(p,p.relative_to(SOURCE_AUDIT))
    tmp.replace(dest)
    print('Portable V4.2 audit bundle:',dest,flush=True)

def restore_resume():
    if FRESH_TRAINING:
        if RESUME_FROM: raise ValueError('Fresh training does not import previous training outputs; unset FRACTURE_RESUME_FROM.')
        return
    if RESUME_FROM:
        src=Path(RESUME_FROM)
    elif not list((OUT/'logs').glob('*_complete.json')) and INPUT.exists():
        candidates=[]
        for p in INPUT.rglob('environment.json'):
            if p.parent.name!='logs': continue
            try: r=json.loads(p.read_text()).get('release_id')
            except (OSError,ValueError): continue
            if r in [LEGACY_RELEASE_ID,RELEASE_ID] and list(p.parent.glob('*_complete.json')) and (p.parent.parent/'checkpoints').is_dir(): candidates.append(p.parent.parent)
        candidates=sorted(set(candidates))
        if not candidates: return
        if len(candidates)>1: raise RuntimeError('Multiple previous training outputs found; set FRACTURE_RESUME_FROM explicitly: '+str(candidates))
        src=candidates[0]
    else: return
    if not src.is_dir(): raise FileNotFoundError(src)
    if src.resolve()==OUT.resolve(): return
    for sub in ['audit','splits','checkpoints','logs','predictions','results','figures']:
        if (src/sub).is_dir():
            for p in (src/sub).rglob('*'):
                if p.is_file():
                    dest=OUT/sub/p.relative_to(src/sub)
                    if not dest.exists():
                        dest.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(p,dest)
    print('Previous output restored; per-fold artifact hashes and fingerprints still required.',flush=True)

def main():
    global ACTIVE_POLICY
    ensure_source_audit()
    restore_resume()
    preserve_legacy_environment()
    print('FINAL MEDICAL PIPELINE V4.5 — screened-link quarantine; no patient independence claim',flush=True)
    # Invalidate any old status before beginning a new audit.
    js(dict(training_allowed=False,reason='audit in progress'),'audit/audit_status.json')
    grouped,external,flow,cand,source_sig=load_v42_audit()
    if source_sig!=EXPECTED_SOURCE_SHA256: raise RuntimeError('Source audit is not the reviewed V4.2 audit')
    internal=grouped.copy(); original_clean=grouped[grouped.eligible].reset_index(drop=True)
    edges=candidate_edges(grouped,cand)
    csv(edges,'audit/all_unique_representative_candidates.csv')
    rows=[]; proposals={}
    for policy in ['existing','filename','filename_visual','all_candidates']:
        proposed,gs,row=grouped_policy(original_clean,edges,policy)
        proposals[policy]=proposed
        rows.append(row); csv(gs,f'audit/group_sizes_{policy}.csv')
    base=proposals['filename_visual']; strict=proposals['all_candidates']
    preview,q,bridges=bridge_quarantine(base,edges)
    review_template=bridges[['path_low','path_high','filename_candidate','high_visual','ncc','mae','same_label','decision']].rename(columns={'path_low':'path_a','path_high':'path_b'}).copy()
    review_template['review_notes']=''
    review_template.loc[review_template.decision.eq('unresolved'),'decision']=''
    csv(review_template,'audit/bridge_review_template.csv')
    csv(bridges,'audit/bridge_edges_preview.csv')
    csv(q,'audit/bridge_quarantine_preview.csv')
    if rows[-1]['group_size_guard_pass']:
        ACTIVE_POLICY='all_candidates'; clean=strict; q=q.iloc[0:0].copy()
    else:
        ACTIVE_POLICY='filename_visual_bridge_quarantine'; clean=preview
    csv(q,'audit/quarantined_representatives.csv')
    quarantine_ids=set(q.duplicate_id)
    # Retain all original group relationships among remaining representatives.
    # Mark omitted representatives only; exact-copy aliases were already ineligible.
    chosen=grouped.eligible & grouped.duplicate_id.isin(quarantine_ids)
    grouped.loc[chosen,'eligible']=False
    grouped.loc[chosen,'exclusion_reason']='unresolved_bridge_quarantine'
    original_to_new=original_clean[['path','group_id']].merge(clean[['path','group_id']],on='path',suffixes=('_old','_new'))
    assert original_to_new.groupby('group_id_old').group_id_new.nunique().le(1).all()
    group_map=original_to_new.drop_duplicates('group_id_old').set_index('group_id_old').group_id_new
    grouped['group_id']=grouped.group_id.map(group_map).fillna(grouped.group_id)
    assert set(grouped.loc[grouped.eligible,'path'])==set(clean.path)
    csv(grouped,'audit/internal_manifest.csv'); csv(clean,'audit/final_group_manifest.csv')
    csv(grouped.groupby(['source','y','exclusion_reason'],dropna=False).size().rename('N').reset_index(),'audit/final_exclusion_by_source_class.csv')
    c=clean.groupby('group_id').agg(N=('y','size'),positive=('y','sum')).reset_index().sort_values('N',ascending=False)
    largest=float(c.N.max()/len(clean)); qfrac=len(q)/len(original_clean)
    m=clean.set_index('path').group_id
    active=edges[edges.decision.ne('different') & edges.path_low.isin(m.index) & edges.path_high.isin(m.index)]
    residual=int(active.path_low.map(m).ne(active.path_high.map(m)).sum())
    assert residual==0
    rows.append(dict(policy=ACTIVE_POLICY+'_final',N=len(clean),groups=len(c),largest_group=int(c.N.max()),largest_group_fraction=largest,mixed_label_groups=int(((c.positive>0)&(c.positive<c.N)).sum()),screening_edges_used=len(active),unresolved_edges_between_groups=residual,group_size_guard_pass=largest<=MAX_GROUP_FRACTION))
    csv(c,'audit/final_group_sizes.csv'); summary=pd.DataFrame(rows); csv(summary,'results/group_policy_summary.csv')
    print(summary.to_string(index=False),flush=True)
    print('All screened pairs:',len(edges),'| Inter-G3 candidate links:',len(bridges),'| Quarantined representatives:',len(q),flush=True)
    print('Quarantine is uncertainty-based exclusion, not confirmed duplication.',flush=True)
    if len(q): print(q.groupby(['source','y']).size().to_string(),flush=True)
    flow.loc[flow.dataset.eq('internal'),['eligible','positive','negative']]=[len(clean),int(clean.y.sum()),int((clean.y==0).sum())]
    csv(flow,'results/dataset_flow.csv'); print(flow.to_string(index=False),flush=True)
    approval=hashlib.sha256((source_sig+sha(SOURCE_AUDIT/'audit/internal_candidate_pairs.csv')+audit_signature(grouped,external)+(sha(PAIR_REVIEW_CSV) if PAIR_REVIEW_CSV else '')+ACTIVE_POLICY+'_v45'+str(MAX_BRIDGE_QUARANTINE_FRACTION)).encode()).hexdigest()
    base_status=dict(audit_sha256=approval,source_audit_sha256=source_sig,policy=ACTIVE_POLICY,largest_group_fraction=largest,exact_dedup_N=len(original_clean),quarantined_N=len(q),quarantine_fraction=qfrac,eligible_N=len(clean),unresolved_edges_between_groups=residual,inter_G3_candidate_links=len(bridges),training_allowed=False)
    js(base_status,'audit/audit_status.json')
    if largest>MAX_GROUP_FRACTION or qfrac>MAX_BRIDGE_QUARANTINE_FRACTION:
        js(dict(base_status,reason='group or quarantine size guard failed'),'audit/audit_status.json')
        raise RuntimeError('AUDIT BLOCKED: group-size or quarantine fraction guard. Review bridge candidates.')
    both(clean,'final internal cohort')
    retention=len(clean)/len(internal)
    print(f'Final internal retention={retention:.2%}; largest retained group={largest:.2%}',flush=True)
    audit_thumb.cache_clear()
    low_retention=retention<MIN_RETAIN_FRACTION
    js(dict(base_status,retention=retention,low_retention=low_retention,approval_matches=(APPROVED_AUDIT_SHA256==approval),audit_only=AUDIT_ONLY),'audit/audit_status.json')
    print('PROVISIONAL COHORT SHA256 (not training approval):',approval,flush=True)
    if largest>MAX_GROUP_FRACTION:
        raise RuntimeError('AUDIT GUARD: oversized group. Review group provenance before partitioning.')
    if low_retention:
        print('REVIEW REQUIRED: low exact-dedup retention. Inspect exclusions, source/label counts, exact-copy verification and unresolved candidates. No training without explicit audit approval.',flush=True)
    folds,cal,test=create_splits(clean)
    split_sha=split_signature(folds,cal,test)
    approval=hashlib.sha256((approval+split_sha).encode()).hexdigest()
    base_status.update(audit_sha256=approval,split_sha256=split_sha,split_policy=SPLIT_POLICY)
    print("FINAL AUDIT SHA256 (cohort + splits):",approval,flush=True)
    # Flag remaining unresolved candidate pairs that cross the actual partitions.
    cand=pd.read_csv(OUT/'audit/internal_candidate_pairs.csv')
    unresolved=cand[cand.action.eq('unresolved_screening_candidate')].copy()
    # Map removed redundant copies onto retained representatives before checking
    # partition membership. Exact-copy conflicts have no retained representative.
    rep=clean.set_index('duplicate_id').path.to_dict()
    original_to_rep=grouped.set_index('path').duplicate_id.map(rep).to_dict()
    unresolved['representative_a']=unresolved.path_a.map(original_to_rep)
    unresolved['representative_b']=unresolved.path_b.map(original_to_rep)
    different=set(map(tuple,edges.loc[edges.decision.eq('different'),['path_low','path_high']].to_numpy()))
    unresolved=unresolved[~pd.Series([tuple(sorted((a,b))) in different if isinstance(a,str) and isinstance(b,str) else False for a,b in zip(unresolved.representative_a,unresolved.representative_b)],index=unresolved.index)].copy()
    for k,(tr,se,va) in enumerate(folds,1):
        membership={p:n for n,d in [('train',tr),('selection',se),('validation',va),('calibration',cal),('test',test)] for p in d.path}
        a=unresolved.representative_a.map(membership); b=unresolved.representative_b.map(membership)
        cross=unresolved[a.notna() & b.notna() & a.ne(b)].copy()
        cross['partition_a']=a.loc[cross.index]; cross['partition_b']=b.loc[cross.index]
        csv(cross,f'audit/fold{k}_unresolved_cross_partition_pairs.csv')
        print(f'Fold {k}: {len(cross)} unadjudicated screened candidate records cross partitions.',flush=True)
        assert cross.empty, 'Strict grouping assertion failed'
    part_rows=[]
    for k,(tr,se,va) in enumerate(folds,1):
        for nm,d in [('train',tr),('checkpoint_selection',se),('outer_validation',va)]: part_rows.append(dict(fold=k,partition=nm,N=len(d),positive=int(d.y.sum()),negative=int((d.y==0).sum()),groups=d.group_id.nunique(),known_patient_ids=int(d.patient_id.ne('').sum())))
    for nm,d in [('calibration',cal),('internal_test',test)]: part_rows.append(dict(fold=0,partition=nm,N=len(d),positive=int(d.y.sum()),negative=int((d.y==0).sum()),groups=d.group_id.nunique(),known_patient_ids=int(d.patient_id.ne('').sum())))
    csv(pd.DataFrame(part_rows),'results/partition_counts.csv')
    print(pd.DataFrame(part_rows).to_string(index=False),flush=True)
    js(dict(base_status,retention=retention,low_retention=low_retention,partition_checks_pass=True,training_allowed=(not AUDIT_ONLY and APPROVED_AUDIT_SHA256==approval),approval_matches=APPROVED_AUDIT_SHA256==approval,audit_only=AUDIT_ONLY),'audit/audit_status.json')
    if not AUDIT_ONLY:
        if approval!=EXPECTED_AUDIT_SHA256 or split_sha!=EXPECTED_SPLIT_SHA256:
            raise RuntimeError('Approved cohort/splits changed; no training. Restore exact audited inputs.')
        if (len(clean),len(q),clean.group_id.nunique(),int(clean.y.sum()),len(cal),len(test))!=(4101,87,419,1586,647,811): raise RuntimeError('Approved cohort count mismatch')
        if len(external['fracatlas'])!=3847 or len(external['mura'])!=3196: raise RuntimeError('Approved external counts changed')
    if AUDIT_ONLY or APPROVED_AUDIT_SHA256!=approval:
        print('AUDIT COMPLETE — no training started.',flush=True)
        print('Review exact_duplicate_components.csv, conflicting_exact_labels.csv, exact_duplicate_sample_verification.csv, partition_counts.csv and unresolved candidates.',flush=True)
        print('After documented review only, set FRACTURE_APPROVED_AUDIT_SHA256 to the NEW audit SHA256 and FRACTURE_AUDIT_ONLY=0.',flush=True)
        return
    save_source_audit_bundle()
    init_tf(); preflight()
    js(dict(audit_sha256=approval,split_sha256=split_sha,planned_runs=40 if RUN_ABLATION else 30,full_model_exports=EXPORT_FULL_MODELS,source_audit=str(SOURCE_AUDIT),status='training'), 'logs/run_status.json')
    variants={'full':MODELS}
    if RUN_ABLATION: variants['minimal']=['RESNET','EFFNET']
    for variant,names in variants.items():
        # Cache unique raw images once per variant, and share among the folds.
        pool=pd.concat([clean,*external.values()],ignore_index=True).drop_duplicates('path'); pool=prepare_cache(pool,variant); csv(pool[['path','cache_path','inpaint_fraction']],f'audit/{variant}_preprocessing.csv')
        lookup=pool.set_index('path').cache_path
        def cached(d): return d.assign(cache_path=d.path.map(lookup))
        tfolds=[tuple(cached(d) for d in fold) for fold in folds]
        targets={'calibration':cached(cal),'internal_test':cached(test),**{n:cached(d) for n,d in external.items()}}
        for name in names:
            for k,(tr,sel,val) in enumerate(tfolds,1):
                train_fold(name,k,tr,sel,val,targets,variant)
                paths=sorted((OUT/'results').glob('*_incremental_metrics.csv'))
                if paths: csv(pd.concat([pd.read_csv(p) for p in paths],ignore_index=True),'results/progress_fold_metrics.csv')
                print('Completed markers:',len(list((OUT/'logs').glob('*_complete.json'))),'/',40 if RUN_ABLATION else 30,flush=True)
        if variant=='full': full_targets=targets
    report(folds,cal,full_targets,variants)
    rs=json.loads((OUT/'logs'/'report_status.json').read_text()); js(dict(audit_sha256=approval,split_sha256=split_sha,planned_runs=40 if RUN_ABLATION else 30,completed_runs=marker_count(),status='complete' if not RUN_OCCLUSION or rs['occlusion_complete'] else 'core_complete_occlusion_pending',**rs),'logs/run_status.json')
    write_reviewer_notes()
    archive_reports()
    print('CORE TRAINING AND REPORTS SAVED:',OUT,flush=True)

# Reconstruct any saved model for inference with the same model factory. For raw
# X-rays, first apply the matching cache/standardization pipeline; model input is
# the processed image in [0,255], not the original arbitrary-resolution file.
def load_trained_model(name,fold,variant='full'):
    if keras is None: init_tf()
    ident=f'{variant}_{name}_fold{fold}'
    spec=json.loads((OUT/'logs'/f'{ident}_model_spec.json').read_text())
    path=OUT/'checkpoints'/f'{ident}.weights.h5'
    if sha(path)!=spec['weights_sha256']: raise RuntimeError('Checkpoint hash mismatch')
    model,base=create_model(name,variant,pretrained=False)
    if spec['selected']=='fine_tuned': fine_tune(base,name)
    model.load_weights(path)
    return model


# ------------------- INTEGRATED REPORT / OCCLUSION RECOVERY -------------------
def inference_init():
    global tf,keras,kh
    import tensorflow as tf
    import keras
    import keras_hub as kh
    env=json.loads((OUT/'logs/environment.json').read_text())
    for k,version in [('tensorflow',tf.__version__),('keras',keras.__version__),('keras_hub',kh.__version__)]:
        if env.get(k)!=version: raise RuntimeError(f'{k} version mismatch: trained {env.get(k)}, current {version}; restore original environment.')
    if keras.backend.backend()!='tensorflow': raise RuntimeError('TensorFlow backend required')
    for g in tf.config.list_physical_devices('GPU'):
        try: tf.config.experimental.set_memory_growth(g,True)
        except RuntimeError: pass
    keras.utils.set_random_seed(SEED)
    try: tf.config.experimental.enable_op_determinism()
    except Exception as e: print('Determinism warning:',e)

def original_batch(frame, index, manifest, name):
    # Same sample order and batch size as saved predictions, rather than a single-image forward pass.
    start=(index//BATCH)*BATCH; stop=min(start+BATCH,len(frame))
    d=manifest.loc[frame.path.iloc[start:stop].tolist()].reset_index(drop=True).copy()
    if not np.array_equal(d.y.to_numpy(),frame.y.iloc[start:stop].to_numpy()): raise RuntimeError('Label alignment failed')
    paths=[]
    for r in d.itertuples():
        if not Path(r.path).is_file() or sha(r.path)!=r.sha256: raise RuntimeError('Original source missing or changed: '+r.path)
        paths.append(cache_image(r,'full')[0])
    d['cache_path']=paths
    x,y=next(iter(dataset(d,name,'full')))
    return np.asarray(x),index-start,frame.prob.iloc[start:stop].to_numpy(float)

def recovery():
    old_error=OUT/'logs/occlusion_error.txt'
    if old_error.exists(): print('ORIGINAL OCCLUSION TRACEBACK:\n'+old_error.read_text(),flush=True)
    status=verified_core_status()
    inference_init()
    manifest=read_saved_manifest(OUT/'audit/fracatlas_audit.csv')
    manifest=manifest[manifest.eligible].set_index('path',drop=False)
    if len(manifest)!=3847: raise RuntimeError('Unexpected FracAtlas count')
    figdir=OUT/'figures/occlusion_recovery'; figdir.mkdir(parents=True,exist_ok=True)
    (OUT/'cache').mkdir(exist_ok=True)
    rows=[]; coverage=[]; failures=[]
    types=[(1,0,'FN'),(0,1,'FP'),(1,1,'TP'),(0,0,'TN')]
    for name in MODELS:
        model=base=None
        try:
            f=load_pred(name,1,'full','fracatlas').reset_index(drop=True)
            if len(f)!=3847 or not f.path.is_unique or set(f.path)!=set(manifest.index): raise RuntimeError('Prediction cohort mismatch')
            if not np.isfinite(f.prob).all(): raise RuntimeError('Invalid probabilities')
            f['pred']=(f.prob>=.5).astype(int)
            selected=[]
            for y,p,typ in types:
                sub=f[(f.y==y)&(f.pred==p)]
                ids=sub.sample(min(CASES_PER_TYPE,len(sub)),random_state=seed_value(name,y,p)).index.tolist()
                selected.extend((i,typ) for i in ids)
                coverage.append(dict(model=name,error_type=typ,available=len(sub),planned=len(ids)))
            keras.backend.clear_session(); gc.collect()
            spec=json.loads((OUT/'logs'/f'full_{name}_fold1_model_spec.json').read_text())
            weights=OUT/'checkpoints'/f'full_{name}_fold1.weights.h5'
            if spec['weights_sha256']!=sha(weights) or spec['preprocess_version']!=PREPROCESS_VERSION: raise RuntimeError('Checkpoint/preprocessing mismatch')
            model,base=create_model(name,'full',pretrained=False)
            if spec['selected']=='fine_tuned': fine_tune(base,name)
            model.load_weights(weights)
            for j,(idx,typ) in enumerate(selected):
                try:
                    xb,offset,ref=original_batch(f,idx,manifest,name)
                    current=np.asarray(model(xb,training=False)).reshape(-1)
                    if not np.allclose(current,ref,atol=1e-5,rtol=1e-5):
                        raise RuntimeError(f'Saved batch prediction mismatch, max diff={np.max(np.abs(current-ref)):.8g}')
                    p=float(current[offset]); saved=float(ref[offset]); x=xb[offset]; s=size_for(name); grid=8
                    if int(p>=.5)!=int(f.loc[idx,'pred']): raise RuntimeError('Restored case class differs from saved class')
                    ims=[]
                    for a,b in itertools.product(range(grid),repeat=2):
                        xx=x.copy(); xa,xb1=round(a*s/grid),round((a+1)*s/grid); ya,yb=round(b*s/grid),round((b+1)*s/grid)
                        xx[xa:xb1,ya:yb]=np.mean(x,axis=(0,1)); ims.append(xx)
                    pp=np.concatenate([np.asarray(model(np.asarray(ims[i:i+BATCH]),training=False)).ravel() for i in range(0,len(ims),BATCH)])
                    if len(pp)!=64 or not np.isfinite(pp).all(): raise RuntimeError('Invalid occlusion scores')
                    raw=(p-pp).reshape(grid,grid); heat=cv2.resize(raw,(s,s),interpolation=cv2.INTER_LINEAR)
                    v=max(float(np.abs(heat).max()),1e-6)
                    stem=f'occlusion_{name}_{j}_{typ}'
                    fig,ax=plt.subplots(1,2,figsize=(8,4)); image=np.clip(x,0,255).astype(np.uint8)
                    ax[0].imshow(image); ax[0].set_title('Processed radiograph')
                    ax[1].imshow(image); im=ax[1].imshow(heat,cmap='coolwarm',vmin=-v,vmax=v,alpha=.55); ax[1].set_title(f'{typ}: fracture score {p:.3f}')
                    for a in ax:a.axis('off')
                    fig.colorbar(im,ax=ax[1],fraction=.046,pad=.04,label='Score drop after masking'); fig.tight_layout(); fig.savefig(figdir/(stem+'.png'),dpi=200); plt.close(fig)
                    np.save(figdir/(stem+'.npy'),raw)
                    rows.append(dict(model=name,fold=1,dataset='fracatlas',path=f.loc[idx,'path'],y=int(f.loc[idx,'y']),prob=p,saved_prob=saved,batch_max_abs_diff=float(np.max(np.abs(current-ref))),pred=int(f.loc[idx,'pred']),error_type=typ,figure=f'figures/occlusion_recovery/{stem}.png',raw_heatmap=f'figures/occlusion_recovery/{stem}.npy',clinical_cause='requires qualified clinical review'))
                    print('OCCLUSION PASS',name,typ,j,flush=True)
                except Exception:
                    failures.append(dict(model=name,case_index=int(idx),traceback=traceback.format_exc())); print(f'OCCLUSION CASE FAILED: {name} {idx}',flush=True); plt.close('all')
        except Exception:
            failures.append(dict(model=name,case_index=-1,traceback=traceback.format_exc())); print('OCCLUSION MODEL FAILED:',name,flush=True)
        finally:
            del model,base; keras.backend.clear_session(); gc.collect()
    csv(pd.DataFrame(rows,columns=['model','fold','dataset','path','y','prob','saved_prob','batch_max_abs_diff','pred','error_type','figure','raw_heatmap','clinical_cause']),'results/occlusion_case_review.csv')
    csv(pd.DataFrame(coverage),'results/occlusion_case_coverage.csv')
    js(failures,'logs/occlusion_recovery_errors.json')
    planned=sum(r['planned'] for r in coverage)
    complete=not failures and len(coverage)==24 and len(rows)==planned and all(any(r['model']==n for r in rows) for n in MODELS)
    report=json.loads((OUT/'logs/report_status.json').read_text())
    report.update(occlusion_requested=True,occlusion_complete=complete)
    js(report,'logs/report_status.json')
    status.update(report,status='complete' if complete else 'core_complete_occlusion_failed')
    js(status,'logs/run_status.json')
    js(dict(complete=complete,planned_cases=planned,saved_cases=len(rows),failures=len(failures),method='fold 1 only, deterministic category sampling, 8x8 mean-fill occlusion, not localization'), 'logs/occlusion_recovery_status.json')
    print(f'OCCLUSION: {len(rows)}/{planned} planned cases; failures={len(failures)}; complete={complete}',flush=True)
    if not complete: print('Inspect logs/occlusion_recovery_errors.json; no training required.',flush=True)


def write_reviewer_notes():
    notes='''REVIEWER RESPONSE EVIDENCE (verify numerical results before writing)
R2: dataset_flow.csv, partition_counts.csv, audit manifests, preprocessing logs, diagnostic metrics with CIs, false_negative_cases.csv and occlusion figures.
R3.1: audit_status.json records the cohort-specific approval for unusually low retention; group-disjoint split assertions; group-level multistart balancing using class counts only with soft source balance where feasible; exact copies deduplicated; all non-adjudicated screening links between eligible representatives remain inside groups; when strict grouping is oversized, G3 groups are preserved and a deterministic graph-degree vertex cover of inter-group screening edges is quarantined from every internal partition. Quarantine is not confirmed duplication and can introduce selection bias; report exclusions by class/source and acknowledge residual indirect or undetected relationships. Grouping may overgroup unrelated images and does not prove duplicate identity; patient IDs only where supplied. No claim of patient-level independence with unknown IDs. Similarity grouping misses some related views/augmentations and may overgroup unrelated images. Rare sources concentrated in one group cannot be represented in every partition; report source/class counts and do not imply source-stratified evaluation.
The calibration and internal-test sets contain only multiregion images. The 420 original-source images are concentrated in two conservative screening groups and are not represented in the internal-test cohort.
R3.2: MURA original labels are normal/abnormal at STUDY level. Image-level scores are exploratory proxy results; not fracture sensitivity. Optional adjudicated fracture labels are required for a fracture-specific MURA result. FracAtlas verified against official CSV.
R3.3: all five fold checkpoints, equal-probability ensemble as primary, best outer fold retrospective sensitivity comparison only. Calibration and thresholds fit on separate development cohort; no test-based model choice.
R3.4: same maximum 30 epochs, fixed architecture-appropriate schedules, frozen vs fine-tuned outer predictions. ViT explicit preset converter, last two blocks, verified weights reload. Hyperparameters are prespecified candidate configurations, not an exhaustive search.
R3.5: fold mean/SD descriptive; paired centered cluster bootstrap (approximate p-values), Holm within dataset and across reported tests; percentile CIs conditional on fitted models; unknown patient IDs limit inference. MURA study-level bootstrap groups include patient IDs.
R3.6: fracture=1, negative=0; MURA abnormal=1. All metrics from aligned per-image probabilities. Precision/NPV undefined if denominator zero. AP is average precision, not trapezoidal PR-AUC. No segmentation IoU claims.
R3.7: retrospective public dataset evaluation, no clinical deployment claims. V3 previously inspected MURA and FracAtlas; V4 is a retrospective re-evaluation, not a newly blinded external validation. Optional fresh independent cohort requires provenance verification. Clinical error causes require radiologist review; no automated diagnostic claims.
R3.8: regenerate abstract, tables and conclusion from CSVs; manually proofread manuscript and write point-by-point response. Code cannot guarantee acceptance or complete prose edits.
Additional saved evidence: calibration_quality.csv (raw/calibrated Brier and ECE), development_threshold_operating_points.csv, false_negatives_sensitivity_thresholds.csv, per-fold learning curves and exact prediction integrity logs. Review logs/run_status.json and report_status.json before claiming completion.
Ablation: full cleaning + standardization versus minimal resize/pad, same grouped splits, augmentation and model schedule. Model-agnostic occlusion replaces V3 Score-CAM/attention, not validated localization.
'''
    (OUT/'results'/'REVIEWER_EVIDENCE_README.txt').write_text(notes)

VARIANTS={'full':MODELS,'minimal':['RESNET','EFFNET']}
CORE_TABLES=['dataset_flow','partition_counts','partition_source_class_counts','fold_metrics','fold_mean_sd','ensemble_diagnostic_metrics_CI','paired_AUC_statistics','preprocessing_ablation','frozen_finetuned_and_best_fold','calibration_thresholds','calibration_quality','development_threshold_operating_points','false_negative_cases','false_negatives_sensitivity_thresholds','generalization_gap','anatomical_subgroups','efficiency_and_training']

def expected_identities():
    return [(v,n,k) for v,names in VARIANTS.items() for n in names for k in range(1,K+1)]

def marker_count():
    return sum((OUT/'logs'/f'{v}_{n}_fold{k}_complete.json').is_file() for v,n,k in expected_identities())

def saved_protocol():
    audit=json.loads((OUT/'audit/audit_status.json').read_text())
    if audit.get('audit_sha256')!=EXPECTED_AUDIT_SHA256 or audit.get('split_sha256')!=EXPECTED_SPLIT_SHA256 or audit.get('partition_checks_pass') is not True:
        raise RuntimeError('Saved audit does not match the approved protocol')
    clean=read_saved_manifest(OUT/'audit/final_group_manifest.csv')
    folds=[tuple(read_saved_manifest(OUT/'splits'/f'fold{k}_{name}.csv') for name in ['train','select','outer_val']) for k in range(1,K+1)]
    cal=read_saved_manifest(OUT/'splits/calibration.csv'); test=read_saved_manifest(OUT/'splits/internal_test.csv')
    if split_signature(folds,cal,test)!=EXPECTED_SPLIT_SHA256: raise RuntimeError('Saved partition contents changed')
    if (len(clean),clean.group_id.nunique(),int(clean.y.sum()),len(cal),len(test))!=(4101,419,1586,647,811): raise RuntimeError('Approved internal counts changed')
    for k,(tr,se,va) in enumerate(folds,1):
        parts=[tr,se,va,cal,test]
        for a,b in itertools.combinations(parts,2):
            if not set(a.group_id).isdisjoint(b.group_id): raise RuntimeError('Group overlap in saved partitions')
        if set(pd.concat(parts).path)!=set(clean.path): raise RuntimeError('Incomplete saved fold')
        cross=pd.read_csv(OUT/'audit'/f'fold{k}_unresolved_cross_partition_pairs.csv')
        if not cross.empty: raise RuntimeError('Cross-partition candidate links found')
    ext={n:read_saved_manifest(OUT/'audit'/f'{n}_audit.csv') for n in ['fracatlas','mura']}
    ext={n:d[d.eligible].reset_index(drop=True) for n,d in ext.items()}
    if (len(ext['fracatlas']),len(ext['mura']))!=(3847,3196): raise RuntimeError('Approved external counts changed')
    return folds,cal,{'calibration':cal,'internal_test':test,**ext}

def required_artifacts(v,n,k,targets,export=False):
    ident=f'{v}_{n}_fold{k}'
    required=[f'checkpoints/{ident}.weights.h5',f'logs/{ident}_training.json',f'logs/{ident}_checkpoint_integrity.json',f'logs/{ident}_history.csv',f'logs/{ident}_model_spec.json',f'results/{ident}_incremental_metrics.csv',f'predictions/{ident}_outer_cv.csv']
    required += [f'predictions/{ident}_{target}.csv' for target in targets]
    if n not in ['CNN','ALEXNET']: required += [f'predictions/{ident}_{stage}_outer.csv' for stage in ['frozen','fine_tuned']]
    if export: required += [f'checkpoints/{ident}.keras']
    return required

def verify_completed_artifacts(folds,targets):
    env_path=OUT/'logs/environment.json'; env_bytes=env_path.read_bytes(); env=json.loads(env_bytes)
    if env.get('release_id')!=RELEASE_ID: raise RuntimeError('Expected verified R2 training environment')
    for v,n,k in expected_identities():
        ident=f'{v}_{n}_fold{k}'; marker=json.loads((OUT/'logs'/f'{ident}_complete.json').read_text()); hashes=marker.get('artifact_sha256',{})
        if marker.get('finished') is not True: raise RuntimeError('Incomplete marker '+ident)
        if marker.get('fingerprint')!=fold_fingerprint(env_bytes,*folds[k-1],targets): raise RuntimeError('Saved training fingerprint mismatch: '+ident)
        required=required_artifacts(v,n,k,targets,env.get('export_full_models',False))
        if not set(required).issubset(hashes): raise RuntimeError('Required artifact hashes missing: '+ident)
        for rel,h in hashes.items():
            pp=Path(rel)
            if pp.is_absolute() or '..' in pp.parts: raise RuntimeError('Unsafe artifact path '+rel)
            f=OUT/pp
            if not f.is_file() or f.stat().st_size==0 or sha(f)!=h: raise RuntimeError('Missing/changed saved artifact: '+rel)
        # Check every prediction file against its exact manifest order and labels.
        for target,d in {'outer_cv':folds[k-1][2],**targets}.items():
            f=load_pred(n,k,v,target)
            if not f.path.equals(d.path.reset_index(drop=True)) or not np.array_equal(f.y.to_numpy(),d.y.to_numpy()): raise RuntimeError('Prediction alignment failed: '+ident+' '+target)
            p=f.prob.to_numpy(float)
            if not np.isfinite(p).all() or np.any((p<0)|(p>1)): raise RuntimeError('Invalid probabilities: '+ident)
    print('VERIFIED all 40 saved runs, artifact hashes, fold fingerprints and prediction alignment.',flush=True)

def verified_core_status():
    status=json.loads((OUT/'logs/run_status.json').read_text())
    if status.get('audit_sha256')!=EXPECTED_AUDIT_SHA256 or status.get('split_sha256')!=EXPECTED_SPLIT_SHA256 or status.get('completed_runs')!=40 or status.get('core_statistics_complete') is not True:
        raise RuntimeError('Core results are not verified complete')
    return status

def core_reports_present():
    try: verified_core_status()
    except (OSError,ValueError,RuntimeError): return False
    return all((OUT/'results'/f'{n}.csv').is_file() and (OUT/'results'/f'{n}.csv').stat().st_size>0 for n in CORE_TABLES)

def occlusion_reports_present():
    try:
        st=verified_core_status(); rs=json.loads((OUT/'logs/occlusion_recovery_status.json').read_text())
        rows=pd.read_csv(OUT/'results/occlusion_case_review.csv')
        coverage=pd.read_csv(OUT/'results/occlusion_case_coverage.csv')
        return st.get('occlusion_complete') is True and rs.get('complete') is True and len(coverage)==24 and len(rows)>0 and len(rows)==rs.get('planned_cases')==rs.get('saved_cases') and all((OUT/p).is_file() for p in list(rows.figure)+list(rows.raw_heatmap))
    except (OSError,ValueError,RuntimeError,KeyError,AttributeError): return False

def archive_reports():
    import zipfile
    archive=OUT.parent/(OUT.name+'_reports.zip'); tmp=archive.with_suffix('.tmp.zip')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for sub in ['audit','splits','predictions','results','figures','logs']:
            for p in sorted((OUT/sub).rglob('*')):
                if p.is_file() and p.suffix not in ['.h5','.keras','.tmp']: z.write(p,p.relative_to(OUT))
        if (OUT/'MODEL_SAVING_README.txt').is_file(): z.write(OUT/'MODEL_SAVING_README.txt','MODEL_SAVING_README.txt')
    tmp.replace(archive)
    print('Report archive:',archive,flush=True)

# ---------------- SUPPLEMENTARY DIAGNOSTICS AND EXPLAINABILITY ----------------
# This extension never modifies existing checkpoints, training histories or
# primary statistical tables. Historical epoch accuracy is not reconstructible.
RUN_EXTRA_EXPLAINABILITY=True
EXTRA_CASES_PER_TYPE=2
CAM_CHANNELS=32
SHAP_PERMUTATIONS=24
LIME_SAMPLES=512
EXTRA_METHOD_SEED=20261203
EXPLAIN_DATASETS=('internal_test','fracatlas','mura')
XAI_RELEASE='three_cohort_xai_v1'

def extended_metrics(y,p):
    m=metrics(y,p,.5)
    tp,tn,fp,fn=[m[k] for k in ('TP','TN','FP','FN')]
    i0=ratio(tn,tn+fp+fn); i1=ratio(tp,tp+fp+fn)
    m.update(recall=m['sensitivity'],IoU_negative=i0,IoU_positive=i1,
             mIoU_classification=(i0+i1)/2 if np.isfinite([i0,i1]).all() else np.nan)
    return m

def extra_metric_figure(f,title,stem,folder):
    y=f.y.to_numpy(int); p=f.prob.to_numpy(float)
    cm=confusion_matrix(y,p>=.5,labels=[0,1]); fig,ax=plt.subplots(1,2,figsize=(9,4))
    labels=['Normal','Abnormal'] if 'mura' in title.lower() else ['Non-fracture','Fracture']
    ax[0].imshow(cm,cmap='Blues'); ax[0].set(xticks=[0,1],yticks=[0,1],xticklabels=labels,yticklabels=labels,xlabel='Predicted score class',ylabel='Reference',title='Confusion matrix (0.5)')
    ax[0].tick_params(axis='x',labelrotation=12)
    for i,j in itertools.product(range(2),repeat=2):
        ax[0].text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else 'black')
    if len(np.unique(y))==2:
        a,b,_=roc_curve(y,p); ax[1].plot(a,b,label=f'AUROC = {roc_auc_score(y,p):.4f}'); ax[1].legend(loc='lower right')
    ax[1].plot([0,1],[0,1],'k--',alpha=.5); ax[1].set(xlim=(0,1),ylim=(0,1.02),xlabel='False-positive rate',ylabel='Recall',title='ROC curve')
    fig.suptitle(title); fig.tight_layout(); fig.savefig(folder/(stem+'.png'),dpi=240); plt.close(fig)

def extra_history_plot(h,ident,folder):
    h=h.copy(); h['global_epoch']=np.arange(1,len(h)+1)
    fig,axes=plt.subplots(1,3,figsize=(14,4)); available=[]
    for ax,tr,va,label in zip(axes,['loss','auc','accuracy'],['val_loss','val_auc','val_accuracy'],['Loss','AUROC','Accuracy']):
        have=[]
        for col,lab in [(tr,'Training'),(va,'Checkpoint selection')]:
            if col in h and pd.to_numeric(h[col],errors='coerce').notna().any():
                ax.plot(h.global_epoch,pd.to_numeric(h[col],errors='coerce'),label=lab); have.append(col)
        if label=='AUROC' and 'val_exact_auc' in h:
            ax.plot(h.global_epoch,h.val_exact_auc,linestyle='--',label='Exact selection AUROC')
        if have: ax.legend(fontsize=8)
        else: ax.text(.5,.5,'Not recorded during training\nCannot reconstruct historical values',ha='center',va='center',transform=ax.transAxes,fontsize=9)
        if 'phase' in h:
            for n in np.flatnonzero(h.phase.astype(str).to_numpy()[1:]!=h.phase.astype(str).to_numpy()[:-1])+1:
                ax.axvline(n+.5,color='gray',linestyle=':',alpha=.7)
        ax.set(xlabel='Epoch (all phases)',ylabel=label,title=label)
        if label!='Loss': ax.set_ylim(0,1.02)
        available.extend(have)
    fig.suptitle(ident+' | validation = checkpoint selection, not outer CV'); fig.tight_layout(); fig.savefig(folder/(ident+'_curves.png'),dpi=240); plt.close(fig)
    return dict(run=ident,epochs=len(h),training_loss='loss' in available,validation_loss='val_loss' in available,training_auc='auc' in available,validation_auc='val_auc' in available,training_accuracy='accuracy' in available,validation_accuracy='val_accuracy' in available)

def previous_manuscript_comparison(oof, en):
    # Values transcribed from the supplied previous manuscript: Table 3 and
    # model-wise Results and Discussion, not from new test predictions.
    # Old external aggregation is described inconsistently in manuscript/code;
    # label these as reported values, not as paired or matched-cohort comparisons.
    old={
        'CNN':      (.6642,.6793,.6544,.5474,.4594,.4425),
        'ALEXNET':  (.7015,.7099,.6533,.6337,.5099,None),
        'RESNET':   (.9403,.9457,.6803,.6443,.5791,.5801),
        'INCEPTION':(.8403,.8798,.7542,.6401,.5712,.5813),
        'EFFNET':   (.9567,.9598,.8836,.5914,.5410,.5488),
        'VIT':      (.4897,.5526,.5100,.5282,.4963,None),
    }
    rows=[]
    def add(n,metric,old_value,new_value,old_protocol,new_protocol,dataset):
        rows.append(dict(model=n,dataset=dataset,metric=metric,previous=old_value,revised=float(new_value),
            difference=float(new_value)-old_value if old_value is not None else np.nan,
            difference_percentage_points=100*(float(new_value)-old_value) if old_value is not None else np.nan,
            previous_protocol=old_protocol,revised_protocol=new_protocol,
            interpretation='descriptive only: changed cohort, training and evaluation; not a paired effect estimate'))
    for n, (mean, best, acc, fa, mu, study) in old.items():
        f=oof[(oof.variant=='full')&(oof.model==n)]
        e=en[(en.variant=='full')&(en.model==n)].set_index('dataset')
        if len(f)!=K or not {'internal_test','fracatlas','mura','mura_study'}.issubset(e.index): raise RuntimeError('Incomplete comparison '+n)
        add(n,'AUROC',mean,f.AUROC.mean(),'previous mean image-level CV','revised mean grouped outer CV','outer_cv')
        add(n,'AUROC',best,f.AUROC.max(),'previous best validation fold','revised best outer fold (descriptive only)','best_outer_fold')
        add(n,'AUROC',mean,e.loc['internal_test','AUROC'],'previous mean CV (not held-out)','revised held-out ensemble','internal_test')
        add(n,'accuracy',acc,e.loc['internal_test','accuracy'],'previous Table 3 best fold','revised held-out ensemble','internal_test')
        for t,value in [('fracatlas',fa),('mura',mu),('mura_study',study)]:
            add(n,'AUROC',value,e.loc[t,'AUROC'],'previous manuscript reported external AUROC','revised screened external ensemble',t)
    comparison=pd.DataFrame(rows)
    csv(comparison,'results/previous_vs_revised_comparison.csv')
    print('PREVIOUS VS REVISED (DESCRIPTIVE; protocols differ)\n'+comparison[['model','dataset','metric','previous','revised','difference']].to_string(index=False),flush=True)
    return comparison

def extra_overlap_ci(f,seed):
    y=f.y.to_numpy(int); p=f.prob.to_numpy(float)>=.5
    inv=cluster_indices(f.group_id); rng=np.random.default_rng(seed)
    a=[]
    for _ in range(BOOT):
        w=boot_weights(inv,rng); tp=w[(y==1)&p].sum(); tn=w[(y==0)&~p].sum(); fp=w[(y==0)&p].sum(); fn=w[(y==1)&~p].sum()
        if tp+fn==0 or tn+fp==0: continue
        d=np.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))
        a.append([float((tp*tn-fp*fn)/d) if d else 0., (ratio(tp,tp+fp+fn)+ratio(tn,tn+fp+fn))/2])
    v=np.asarray(a).reshape(-1,2); r={'bootstrap_valid':len(v),'bootstrap_groups':int(inv.max()+1)}
    for i,k in enumerate(['MCC','mIoU_classification']):
        z=v[:,i]; z=z[np.isfinite(z)]; r[k+'_CI_low'],r[k+'_CI_high']=np.percentile(z,[2.5,97.5]) if len(z) else (np.nan,np.nan)
    return r

def extra_diagnostics(targets):
    folder=OUT/'figures'/'extended_diagnostics'; folder.mkdir(parents=True,exist_ok=True)
    hf=OUT/'figures'/'fold_training_curves'; hf.mkdir(parents=True,exist_ok=True)
    rows=[]; histories=[]; oof_rows=[]; ens_rows=[]
    for v,n,k in expected_identities():
        ident=f'{v}_{n}_fold{k}'
        histories.append(extra_history_plot(pd.read_csv(OUT/'logs'/f'{ident}_history.csv'),ident,hf))
        for t in ['outer_cv',*targets]:
            f=load_pred(n,k,v,t); row=dict(variant=v,model=n,fold=k,dataset=t,**extended_metrics(f.y,f.prob)); rows.append(row)
            if t=='outer_cv': oof_rows.append(row)
            extra_metric_figure(f,ident+' | '+t,ident+'_'+t,folder)
            if t=='mura':
                st=study_pool(f); rows.append(dict(variant=v,model=n,fold=k,dataset='mura_study',**extended_metrics(st.y,st.prob)))
                extra_metric_figure(st,ident+' | mura_study',ident+'_mura_study',folder)
    for v,names in VARIANTS.items():
        for n in names:
            for t in targets:
                f=ensemble(n,v,t); evaluations={t:f}
                if t=='mura': evaluations['mura_study']=study_pool(f)
                for label,z in evaluations.items():
                    ens_rows.append(dict(variant=v,model=n,dataset=label,**extended_metrics(z.y,z.prob),**extra_overlap_ci(z,seed_value(v,n,label,'overlap_ci'))))
                    extra_metric_figure(z,f'{v} {n} | {label} ensemble',f'{v}_{n}_{label}_ensemble',folder)
    fold=pd.DataFrame(rows); oof=pd.DataFrame(oof_rows); en=pd.DataFrame(ens_rows)
    csv(fold,'results/extended_fold_diagnostic_metrics.csv'); csv(en,'results/extended_ensemble_diagnostic_metrics.csv')
    cols=['AUROC','MCC','mIoU_classification','IoU_negative','IoU_positive','accuracy','precision','recall','F1','specificity']
    summary=oof.groupby(['variant','model'])[cols].agg(['mean','std']).reset_index(); summary.columns=['_'.join(c).strip('_') for c in summary.columns]; csv(summary,'results/extended_outer_cv_mean_sd.csv')
    csv(pd.DataFrame(histories),'results/fold_history_metric_availability.csv')
    previous_manuscript_comparison(oof,en)
    pooled=[]
    for v,names in VARIANTS.items():
        for n in names:
            f=pd.concat([load_pred(n,k,v,'outer_cv') for k in range(1,K+1)],ignore_index=True)
            if f.path.duplicated().any(): raise RuntimeError('OOF duplicate: '+n)
            pooled.append(dict(variant=v,model=n,dataset='pooled_outer_cv',**extended_metrics(f.y,f.prob)))
            extra_metric_figure(f,f'{v} {n} | pooled outer CV',f'{v}_{n}_pooled_outer_cv',folder)
    csv(pd.DataFrame(pooled),'results/extended_pooled_oof_metrics.csv')
    ranks=summary[summary.variant.eq('full')].sort_values(['AUROC_mean','model'],ascending=[False,True]).reset_index(drop=True)
    overall=str(ranks.iloc[0].model); cnn=str(ranks[ranks.model.ne('VIT')].iloc[0].model)
    ranks['selected_overall']=ranks.model.eq(overall); ranks['selected_cnn_for_standard_scorecam']=ranks.model.eq(cnn)
    csv(ranks,'results/explainability_development_model_selection.csv')
    print('DEVELOPMENT-SELECTED ARCHITECTURE:',overall,'| CNN Score-CAM:',cnn,flush=True)
    print('Historical accuracy curves available:',sum(h['training_accuracy'] and h['validation_accuracy'] for h in histories),'/40',flush=True)
    print(en[['variant','model','dataset','AUROC','MCC','mIoU_classification','accuracy','precision','recall','F1']].to_string(index=False),flush=True)
    return overall,cnn

def extra_predict(model,images):
    a=np.asarray(images,np.float32); result=[]
    for i in range(0,len(a),BATCH): result.extend(np.asarray(model(a[i:i+BATCH],training=False)).reshape(-1))
    p=np.asarray(result,float)
    if len(p)!=len(a) or not np.isfinite(p).all() or (p<0).any() or (p>1).any(): raise RuntimeError('Invalid explanation predictions')
    return p

def scorecam_probe(model,base,name):
    # Last connected spatial activation, before global average pooling.
    # For ViT a patch-token adaptation is separate, not canonical convolutional Score-CAM.
    if base is None:
        layers=[l for l in model.layers if isinstance(l,keras.layers.Conv2D)]
        tensor=layers[-1].output; layer=layers[-1].name
    else:
        nodes=base._inbound_nodes
        if not nodes: raise RuntimeError('Backbone has no connected outer model node')
        tensor=nodes[-1].output_tensors[0]; layer=base.name+' output'
    return keras.Model(model.inputs,tensor),layer

def extra_scorecam(model,probe,x,name):
    a=np.asarray(probe(x[None],training=False))[0]
    if name=='VIT':
        if a.ndim!=2: raise ValueError('Unexpected ViT token tensor')
        count=a.shape[0]-1; side=int(np.sqrt(count))
        if side*side!=count: raise ValueError('Cannot reshape ViT patch tokens')
        a=a[1:].reshape(side,side,a.shape[-1])
    if a.ndim!=3: raise ValueError('Unexpected feature map rank')
    a=np.maximum(a,0); s=x.shape[0]
    order=np.argsort(-np.std(a,axis=(0,1)),kind='stable')[:CAM_CHANNELS]
    maps=[]; masks=[]; indices=[]
    for j in order:
        raw=cv2.resize(a[...,j],(s,s),interpolation=cv2.INTER_LINEAR); spread=float(raw.max()-raw.min())
        if spread<=1e-8: continue
        maps.append(raw); masks.append((raw-raw.min())/spread); indices.append(int(j))
    if not masks: raise RuntimeError('No nonconstant Score-CAM activation channels')
    baseline=float(extra_predict(model,np.zeros_like(x)[None])[0]); masked=extra_predict(model,x[None]*np.asarray(masks)[...,None]); delta=masked-baseline
    # Softmax weighting of fracture score changes; top-channel approximation.
    weights=np.exp(delta-delta.max()); weights/=weights.sum()
    heat=np.maximum(np.tensordot(weights,np.asarray(maps),axes=1),0); peak=float(heat.max())
    if peak>0: heat/=peak
    return heat,dict(channels=indices,weights=weights.tolist(),baseline_score=baseline,masked_scores=masked.tolist(),method='patch-token Score-CAM adaptation' if name=='VIT' else 'top-32 channel Score-CAM')

def segment_radiograph(x):
    from skimage.segmentation import slic
    seg=slic(np.clip(x/255.,0,1),n_segments=24,compactness=8,start_label=0,channel_axis=-1,convert2lab=False)
    _,inv=np.unique(seg,return_inverse=True); return inv.reshape(seg.shape).astype(int)

def mask_scores(model,x,seg,masks):
    # Fixed black baseline, same image preprocessing domain as saved model.
    masks=np.asarray(masks,np.float32); scores=[]
    for i in range(0,len(masks),BATCH):
        active=masks[i:i+BATCH][:,seg]; scores.extend(extra_predict(model,active[...,None]*x[None]))
    return np.asarray(scores,float)

def permutation_shap(model,x,seg,rng):
    # Monte Carlo Shapley values over superpixel coalitions, with a fixed black
    # reference. This is a model-agnostic SHAP estimator, not pixel-level DeepSHAP.
    n=int(seg.max()+1); total=np.zeros(n,float); bases=[]; ends=[]
    for _ in range(SHAP_PERMUTATIONS):
        order=rng.permutation(n); mask=np.zeros((n+1,n),np.float32)
        mask[np.arange(1,n+1),order]=1; mask=np.cumsum(mask,axis=0)
        p=mask_scores(model,x,seg,mask); total[order]+=np.diff(p); bases.append(p[0]); ends.append(p[-1])
    phi=total/SHAP_PERMUTATIONS; residual=float(phi.sum()-(np.mean(ends)-np.mean(bases)))
    if abs(residual)>1e-6: raise RuntimeError('Shapley additivity check failed')
    return phi[seg],dict(superpixel_values=phi.tolist(),baseline_score=float(np.mean(bases)),full_score=float(np.mean(ends)),additivity_residual=residual,permutations=SHAP_PERMUTATIONS,method='Monte Carlo permutation SHAP over superpixels')

def local_lime(model,x,seg,rng):
    # LIME image algorithm: perturb superpixel presence, locally weight by
    # cosine distance, and fit a weighted ridge surrogate for the fracture score.
    from sklearn.linear_model import Ridge
    n=int(seg.max()+1); mask=rng.integers(0,2,size=(LIME_SAMPLES,n)).astype(np.float32); mask[0]=1; mask[1]=0
    p=mask_scores(model,x,seg,mask); norm=np.linalg.norm(mask,axis=1); dist=1-np.divide(mask.sum(axis=1),norm*np.sqrt(n),out=np.zeros(len(mask)),where=norm>0)
    w=np.exp(-(dist**2)/(2*.25**2)); surrogate=Ridge(alpha=1.).fit(mask,p,sample_weight=w)
    coeff=np.asarray(surrogate.coef_,float)
    return coeff[seg],dict(superpixel_values=coeff.tolist(),surrogate_intercept=float(surrogate.intercept_),weighted_R2=float(surrogate.score(mask,p,sample_weight=w)),local_prediction=float(surrogate.predict(np.ones((1,n)))[0]),full_score=float(p[0]),samples=LIME_SAMPLES,kernel_width=.25,method='LIME-style weighted ridge image surrogate (local implementation)')

def save_extra_overlay(x,heat,method,stem,folder,title):
    if not np.isfinite(heat).all(): raise RuntimeError('Nonfinite explanation heatmap')
    rgb=np.clip(x,0,255).astype(np.uint8); signed=method!='ScoreCAM'; vmax=max(float(np.abs(heat).max()),1e-8)
    fig,ax=plt.subplots(1,3,figsize=(11,4)); ax[0].imshow(rgb); ax[0].set_title('Processed radiograph')
    kw=dict(cmap='coolwarm' if signed else 'jet',vmin=-vmax if signed else 0,vmax=vmax)
    im=ax[1].imshow(heat,**kw); ax[1].set_title(method+' attribution'); ax[2].imshow(rgb); ax[2].imshow(heat,alpha=.48,**kw); ax[2].set_title('Heatmap overlay')
    for a in ax:a.axis('off')
    fig.suptitle(title,fontsize=10); fig.colorbar(im,ax=ax[1],fraction=.046,pad=.03); fig.savefig(folder/(stem+'.png'),dpi=240,bbox_inches='tight'); plt.close(fig)
    np.save(folder/(stem+'.npy'),heat)
    return str((folder/(stem+'.png')).relative_to(OUT)),str((folder/(stem+'.npy')).relative_to(OUT))

def extra_explainability(overall,cnn,targets):
    inference_init()
    from skimage.segmentation import slic  # fail clearly if dependency missing
    folder=OUT/'figures'/'advanced_explainability_all_cohorts'; folder.mkdir(parents=True,exist_ok=True)
    rows=[]; failures=[]; planned=[]
    names=list(dict.fromkeys([overall,cnn]))
    manifests={t:targets[t].set_index('path',drop=False) for t in EXPLAIN_DATASETS}
    # Deterministic case selection, fixed fold 1 (never select the best test fold).
    # MURA categories refer to normal/abnormal reference, not fracture truth.
    for n in names:
        model=base=probe=None
        try:
            keras.backend.clear_session(); gc.collect()
            spec=json.loads((OUT/'logs'/f'full_{n}_fold1_model_spec.json').read_text()); weights=OUT/'checkpoints'/f'full_{n}_fold1.weights.h5'
            if sha(weights)!=spec['weights_sha256'] or spec['preprocess_version']!=PREPROCESS_VERSION: raise RuntimeError('Checkpoint mismatch')
            model,base=create_model(n,'full',pretrained=False)
            if spec['selected']=='fine_tuned': fine_tune(base,n)
            model.load_weights(weights)
            try: probe,layer=scorecam_probe(model,base,n)
            except Exception:
                failures.append(dict(model=n,method='ScoreCAM_probe',traceback=traceback.format_exc())); layer='unavailable'
            methods=['ScoreCAM','SHAP','LIME'] if n==overall else ['ScoreCAM']
            for t in EXPLAIN_DATASETS:
                manifest=manifests[t]
                f=load_pred(n,1,'full',t).reset_index(drop=True); f['pred']=(f.prob>=.5).astype(int)
                if not f.path.is_unique or set(f.path)!=set(manifest.index): raise RuntimeError('XAI manifest mismatch: '+t)
                out=folder/t; out.mkdir(parents=True,exist_ok=True)
                task='abnormality proxy (fracture score)' if t=='mura' else 'fracture'
                for y,p,typ in [(1,0,'FN'),(0,1,'FP'),(1,1,'TP'),(0,0,'TN')]:
                    sub=f[(f.y==y)&(f.pred==p)]; ids=sub.sample(min(EXTRA_CASES_PER_TYPE,len(sub)),random_state=seed_value(n,t,y,p,EXTRA_METHOD_SEED)).index.tolist()
                    planned.append(dict(model=n,dataset=t,task=task,category=typ,available=len(sub),cases=len(ids),methods='|'.join(methods)))
                    for idx in ids:
                        try:
                            xb,offset,ref=original_batch(f,idx,manifest,n); current=extra_predict(model,xb)
                            if not np.allclose(current,ref,atol=1e-5,rtol=1e-5): raise RuntimeError('Original inference batch verification failed')
                            x=xb[offset]; seg=None
                        except Exception:
                            failures.append(dict(model=n,dataset=t,index=int(idx),method='batch_verification',traceback=traceback.format_exc())); continue
                        for method in methods:
                            stem=f'{n}_fold1_{t}_{typ}_{idx}_{method}'
                            done=out/(stem+'_done.json')
                            # Reuse only case artifacts with exact configuration, input, weights and file hashes.
                            config=dict(release=XAI_RELEASE,model=n,dataset=t,index=int(idx),method=method,path=str(f.loc[idx,'path']),weight_sha=spec['weights_sha256'],image_sha=str(manifest.loc[f.loc[idx,'path'],'sha256']),saved_probability=float(ref[offset]),cam_channels=CAM_CHANNELS,shap_permutations=SHAP_PERMUTATIONS,lime_samples=LIME_SAMPLES,seed=EXTRA_METHOD_SEED)
                            try:
                                if done.is_file() and not FORCE_REBUILD_OCCLUSION:
                                    old=json.loads(done.read_text())
                                    if old.get('config')==config and old.get('hashes') and all((OUT/rel).is_file() and sha(OUT/rel)==h for rel,h in old['hashes'].items()):
                                        rows.append(old['row']); print('XAI RESUME:',stem,flush=True); continue
                                rng=np.random.default_rng(seed_value(n,t,idx,method,EXTRA_METHOD_SEED))
                                extra_files=[]
                                if method=='ScoreCAM':
                                    if probe is None: raise RuntimeError('Score-CAM feature probe unavailable')
                                    heat,details=extra_scorecam(model,probe,x,n); details['activation_layer']=layer
                                else:
                                    if seg is None: seg=segment_radiograph(x)
                                    heat,details=(permutation_shap if method=='SHAP' else local_lime)(model,x,seg,rng)
                                    segpath=out/(stem+'_segments.npy'); np.save(segpath,seg); extra_files.append(str(segpath.relative_to(OUT)))
                                figure,raw=save_extra_overlay(x,heat,method,stem,out,f'{n} fold 1 | {t} | {typ} | fracture score {current[offset]:.3f} | {details["method"]}')
                                details.update(dataset=t,reference_task=task,explained_output='fracture score',fold=1)
                                detailpath=str((out/(stem+'.json')).relative_to(OUT)); js(details,detailpath)
                                row=dict(model=n,fold=1,dataset=t,task=task,path=f.loc[idx,'path'],y=y,pred=p,prob=float(current[offset]),category=typ,method=method,implementation=details['method'],figure=figure,heatmap=raw,details=detailpath)
                                js(dict(config=config,row=row,hashes={rel:sha(OUT/rel) for rel in [figure,raw,detailpath,*extra_files]}),str(done.relative_to(OUT)))
                                rows.append(row); print('EXPLAINABILITY SAVED:',stem,flush=True)
                            except Exception:
                                failures.append(dict(model=n,dataset=t,index=int(idx),method=method,traceback=traceback.format_exc())); plt.close('all')
        except Exception:
            failures.append(dict(model=n,method='model_restore',traceback=traceback.format_exc()))
        finally:
            del model,base,probe; keras.backend.clear_session(); gc.collect()
    csv(pd.DataFrame(rows,columns=['model','fold','dataset','task','path','y','pred','prob','category','method','implementation','figure','heatmap','details']),'results/advanced_explainability_cases.csv')
    csv(pd.DataFrame(planned),'results/advanced_explainability_coverage.csv'); js(failures,'logs/advanced_explainability_errors.json')
    expected=sum(r['cases']*len(r['methods'].split('|')) for r in planned)
    complete=not failures and len(planned)==4*len(names)*len(EXPLAIN_DATASETS) and len(rows)==expected and expected>0
    js(dict(complete=complete,planned=expected,saved=len(rows),failures=len(failures),overall_model=overall,standard_scorecam_cnn=cnn,fold=1,datasets=list(EXPLAIN_DATASETS),selection='mean outer CV AUROC, not held-out or external performance',release=XAI_RELEASE),'logs/advanced_explainability_status.json')
    return complete

def extra_reports(targets):
    # Every run is repeatable from verified predictions/histories; no training.
    overall,cnn=extra_diagnostics(targets)
    notes='''Extended diagnostics: raw fracture score threshold 0.5. Recall = sensitivity. Classification mIoU = average of positive and negative class IoUs from the binary confusion matrix, NOT segmentation mask IoU. MURA is abnormality, not fracture. Fold history curves use checkpoint-selection validation, not outer CV. Historical accuracy is unavailable unless recorded during fit; missing values are not reconstructed. Future AUTO training logs BinaryAccuracy. Explainability uses mean outer CV AUROC to select the architecture, fixed Fold 1, deterministic case sampling by prediction category on internal test, FracAtlas and MURA images. MURA categories compare normal/abnormal study labels to fracture-score threshold, not fracture labels. No pixel map of a pooled study score is claimed. Individual fold and ensemble ROC/confusion figures cover all cohorts including MURA study-level. Previous-manuscript comparisons use reported source values; changes are descriptive, not paired effects. These are individual-model maps, not ensemble explanations or clinical localization. Score-CAM is a top-channel approximation; ViT patch-token adaptation is not canonical CNN Score-CAM, so a separate best CNN is also selected if needed. SHAP uses Monte Carlo permutation Shapley values over superpixels with a fixed black baseline; LIME is a local weighted-ridge image surrogate implementation with saved fidelity R2. No external SHAP/LIME packages are required. Heatmaps are on processed model inputs and are exploratory. No patient-level independence claim.\n'''
    (OUT/'results'/'EXTENDED_DIAGNOSTICS_README.txt').write_text(notes)
    complete=False
    if RUN_EXTRA_EXPLAINABILITY:
        try: complete=extra_explainability(overall,cnn,targets)
        except Exception:
            (OUT/'logs'/'advanced_explainability_fatal.txt').write_text(traceback.format_exc()); js(dict(complete=False,error='see advanced_explainability_fatal.txt'),'logs/advanced_explainability_status.json')
    status=verified_core_status(); history=pd.read_csv(OUT/'results/fold_history_metric_availability.csv'); nacc=int((history.training_accuracy & history.validation_accuracy).sum()); status.update(extended_diagnostics_complete=True,advanced_explainability_requested=RUN_EXTRA_EXPLAINABILITY,advanced_explainability_complete=complete,historical_accuracy_curves_available=nacc,historical_accuracy_curves_missing=len(history)-nacc)
    pending=[]
    if status.get('occlusion_requested') and not status.get('occlusion_complete'): pending.append('occlusion')
    if RUN_EXTRA_EXPLAINABILITY and not complete: pending.append('advanced_explainability')
    status['status']='core_complete_'+'_and_'.join(pending)+'_pending' if pending else 'complete'
    js(status,'logs/run_status.json')
    print('EXTENDED DIAGNOSTICS SAVED | advanced explainability complete:',complete,flush=True)


# ---------------- MANUSCRIPT STATISTICAL TESTS (SUPPLEMENTARY + PRIMARY) ----------------
from scipy import stats as scipy_stats
STAT_ALPHA=0.05
STAT_RELEASE='v45_manuscript_statistics_v1'
RUN_BRIGHTNESS_TEST=True
BRIGHTNESS_GROUPS_PER_CLASS=40

def stat_adjust(p,method):
    # Retain the full planned family: undefined comparisons are conservatively
    # counted as p=1 for adjustment, but remain NA in the reported results.
    p=np.asarray(p,float); valid=np.isfinite(p)
    if np.any((p[valid]<0)|(p[valid]>1)): raise ValueError('Invalid p-values')
    q=np.where(valid,p,1.); order=np.argsort(q,kind='stable'); n=len(q)
    if not n: return q
    if method=='holm': a=np.maximum.accumulate(q[order]*(n-np.arange(n)))
    elif method=='bh': a=np.minimum.accumulate((q[order]*n/np.arange(1,n+1))[::-1])[::-1]
    else: raise ValueError(method)
    result=np.empty(n,float); result[order]=np.clip(a,0,1); result[~valid]=np.nan
    return result

def stat_pair_t(a,b):
    a=np.asarray(a,float); b=np.asarray(b,float)
    if a.shape!=b.shape or len(a)<2 or not np.isfinite(a).all() or not np.isfinite(b).all(): raise ValueError('Invalid paired observations')
    d=a-b; sd=float(np.std(d,ddof=1)); mean=float(d.mean()); n=len(d)
    if sd<=1e-15:
        # Constant differences have no estimable sampling variance; do not
        # manufacture a p-value or declare superiority.
        return dict(delta_AUC=mean,SD_difference=sd,t_statistic=np.nan,p_raw=np.nan,CI_low=np.nan,CI_high=np.nan,cohen_dz=np.nan,test_status='zero variance; t inference undefined')
    t,p=scipy_stats.ttest_rel(a,b); h=float(scipy_stats.t.ppf(.975,n-1)*sd/np.sqrt(n))
    return dict(delta_AUC=mean,SD_difference=sd,t_statistic=float(t),p_raw=float(p),CI_low=mean-h,CI_high=mean+h,cohen_dz=mean/sd,test_status='computed; overlapping CV folds')

def stat_add_corrections(f,raw='p_raw',suffix=''):
    f=f.copy()
    for meth,label in [('holm','Holm'),('bh','BH_FDR')]:
        key='p_'+label+suffix; f[key]=stat_adjust(f[raw],meth)
        f['significant_'+label+suffix]=np.where(f[key].isna(),'undefined',np.where(f[key]<STAT_ALPHA,'yes','no'))
    return f

def stat_heatmap(f,names,col,title,path):
    names=list(names); lookup={x:i for i,x in enumerate(names)}; a=np.full((len(names),len(names)),np.nan)
    for r in f.itertuples():
        i,j=lookup[r.A],lookup[r.B]; a[i,j]=a[j,i]=getattr(r,col)
    # Colors encode evidence as -log10(p), not the sign of the effect.
    v=-np.log10(np.clip(a,1e-16,1)); fig,ax=plt.subplots(figsize=(7.7,6.4)); im=ax.imshow(np.ma.masked_invalid(v),cmap='Blues',vmin=0,vmax=max(2.,float(np.nanmax(v)) if np.isfinite(v).any() else 2.))
    for i,j in itertools.product(range(len(names)),repeat=2):
        x=a[i,j]; label='—' if i==j else ('NA' if not np.isfinite(x) else f'{x:.3g}'+('*' if x<STAT_ALPHA else ''))
        ax.text(j,i,label,ha='center',va='center',fontsize=9,color='white' if np.isfinite(v[i,j]) and v[i,j]>im.norm.vmax*.6 else 'black')
    ax.set(xticks=np.arange(len(names)),yticks=np.arange(len(names)),xticklabels=names,yticklabels=names,title=title); ax.tick_params(axis='x',labelrotation=30)
    fig.colorbar(im,ax=ax,label='−log10(p)'); fig.text(.5,.015,'* adjusted or raw p < 0.05 as labelled; NA = undefined',ha='center',fontsize=9); fig.tight_layout(rect=[0,.04,1,1]); fig.savefig(path,dpi=300); plt.close(fig)

def stat_cv(folds):
    scores={}; rows=[]
    for v,ns in VARIANTS.items():
        for n in ns:
            for k in range(1,K+1):
                f=load_pred(n,k,v,'outer_cv'); ref=folds[k-1][2]
                if not f.path.equals(ref.path.reset_index(drop=True)) or not np.array_equal(f.y,ref.y): raise RuntimeError('CV statistical alignment failed')
                if set(f.y)!={0,1}: raise RuntimeError('Both labels needed for AUROC')
                rows.append(dict(variant=v,model=n,fold=k,N=len(f),AUROC=roc_auc_score(f.y,f.prob)))
            scores[v,n]=np.array([r['AUROC'] for r in rows if r['variant']==v and r['model']==n])
    csv(pd.DataFrame(rows),'results/statistical_cv_fold_AUROC.csv')
    ci=[]
    for (v,n),a in scores.items():
        sd=float(a.std(ddof=1)); se=sd/np.sqrt(len(a)); h=float(scipy_stats.t.ppf(.975,len(a)-1)*se)
        ci.append(dict(variant=v,model=n,n_folds=len(a),df=len(a)-1,mean_AUROC=float(a.mean()),SD=sd,SE=se,CI_low=float(a.mean()-h),CI_high=float(a.mean()+h),method='nominal Student t interval; descriptive, overlapping training folds; not clipped'))
    ci=pd.DataFrame(ci); csv(ci,'results/statistical_cv_AUROC_t_CI.csv')
    pairs=[]
    for a,b in itertools.combinations(MODELS,2):
        x,y=scores['full',a],scores['full',b]; pairs.append(dict(A=a,B=b,n_folds=K,df=K-1,AUC_A=float(x.mean()),AUC_B=float(y.mean()),**stat_pair_t(x,y)))
    f=stat_add_corrections(pd.DataFrame(pairs)); f['method']='two-sided paired t-test; supplementary only; correlated CV folds'; f['family']='15 architecture pairs on outer CV'
    if len(f)!=15: raise RuntimeError('Expected 15 architecture pairs')
    csv(f,'results/statistical_tests_paired_t_CV.csv')
    folder=OUT/'figures'/'statistical_tests'; folder.mkdir(parents=True,exist_ok=True)
    for col,label in [('p_raw','raw'),('p_Holm','Holm'),('p_BH_FDR','BH-FDR')]: stat_heatmap(f,MODELS,col,f'Outer CV paired t-tests ({label}) — supplementary',folder/f'cv_ttest_{col}.png')
    q=ci[ci.variant.eq('full')]; fig,ax=plt.subplots(figsize=(7.5,4.5)); ax.errorbar(q.mean_AUROC,np.arange(len(q)),xerr=[q.mean_AUROC-q.CI_low,q.CI_high-q.mean_AUROC],fmt='o',capsize=4); ax.set(yticks=np.arange(len(q)),yticklabels=q.model,xlabel='AUROC (nominal 95% t interval)',title='Outer CV mean AUROC — descriptive'); ax.axvline(.5,ls='--',alpha=.5); fig.tight_layout(); fig.savefig(folder/'cv_AUROC_t_CI.png',dpi=300); plt.close(fig)
    return f,ci

def stat_primary(targets):
    # Same held-out examples, same cluster resamples across architectures.
    # MURA image- and study-level are separate abnormality analyses.
    pairs=[]; ablation=[]
    for t in ['internal_test','fracatlas','mura','mura_study']:
        base_t='mura' if t=='mura_study' else t
        if base_t not in targets: raise RuntimeError('Missing statistical target '+t)
        frames={n:ensemble(n,'full',base_t) for n in MODELS}
        if t=='mura_study': frames={n:study_pool(x) for n,x in frames.items()}
        f=paired_stats(frames,t); f=stat_add_corrections(f,suffix='_within_dataset'); pairs.append(f)
        if t in ['internal_test','fracatlas']:
            for n in VARIANTS['minimal']:
                f0=ensemble(n,'minimal',t); z=paired_stats({'full':frames[n],'minimal':f0},f'{t}_{n}_ablation'); z['dataset']=t; z['model']=n; ablation.append(z)
    p=pd.concat(pairs,ignore_index=True); p=stat_add_corrections(p,suffix='_all_60_tests'); p['task']=np.where(p.dataset.str.startswith('mura'),'abnormality','fracture'); p['family']='15 pairs per cohort; 60 global tests; conditional on trained ensembles'
    if len(p)!=60: raise RuntimeError('Expected 60 ensemble comparisons')
    csv(p,'results/statistical_tests_cluster_bootstrap_all_cohorts.csv')
    a=stat_add_corrections(pd.concat(ablation,ignore_index=True),suffix='_all_ablation_tests'); a['family']='4 prespecified full/minimal comparisons; separate exploratory family'; csv(a,'results/statistical_tests_preprocessing_ablation.csv')
    folder=OUT/'figures'/'statistical_tests'; folder.mkdir(parents=True,exist_ok=True)
    for t,g in p.groupby('dataset'):
        for col in ['p_Holm_within_dataset','p_BH_FDR_within_dataset','p_Holm_all_60_tests']:
            stat_heatmap(g,MODELS,col,f'{t}: paired cluster bootstrap ({col})',folder/f'{t}_{col}.png')
    return p,a

def stat_brightness(folds):
    # Sample at most 40 distinct screening groups per class, development only.
    # Restrict to multiregion to avoid comparing the two source-specific giant
    # original groups; compare full-frame intensity immediately before and after
    # the exact TensorFlow standardization used for 224x224 model inputs.
    global tf
    import tensorflow as tf
    dev=pd.concat([x[2] for x in folds],ignore_index=True)
    if dev.path.duplicated().any(): raise RuntimeError('Duplicate development path')
    if (dev.groupby('group_id').y.nunique()>1).any(): raise RuntimeError('Mixed label screening group')
    dev=dev[dev.source.eq('multiregion')].sort_values(['group_id','path']); rng=np.random.default_rng(seed_value('brightness_group_sample')); rows=[]
    for y in [0,1]:
        d=dev[dev.y.eq(y)]; ids=np.array(sorted(d.group_id.unique())); pick=rng.choice(ids,size=min(BRIGHTNESS_GROUPS_PER_CLASS,len(ids)),replace=False)
        for gid in pick:
            pool=d[d.group_id.eq(gid)]; r=next(pool.iloc[[int(rng.integers(len(pool)))]].itertuples())
            if not Path(r.path).is_file() or sha(r.path)!=r.sha256: raise RuntimeError('Brightness source file missing/changed: '+r.path)
            cp,_=cache_image(r,'full')
            with tf.device('/CPU:0'):
                x=tf.cast(tf.image.resize(tf.io.decode_png(tf.io.read_file(cp),channels=3),(224,224),antialias=True),tf.float32); z=standardize(x)
                before=float(tf.reduce_mean(x).numpy()); after=float(tf.reduce_mean(z).numpy())
            rows.append(dict(path=r.path,group_id=gid,source=r.source,y=y,mean_before_standardization=before,mean_after_standardization=after))
    d=pd.DataFrame(rows); csv(d,'results/brightness_confound_sample.csv'); out=[]
    for col in ['mean_before_standardization','mean_after_standardization']:
        a=d.loc[d.y.eq(1),col].to_numpy(); b=d.loc[d.y.eq(0),col].to_numpy()
        for equal in [True,False]:
            t=p=np.nan
            if min(len(a),len(b))>=2 and (a.var(ddof=1)+b.var(ddof=1))>1e-15: t,p=scipy_stats.ttest_ind(a,b,equal_var=equal)
            out.append(dict(stage=col,method='Student independent t-test (legacy type)' if equal else 'Welch independent t-test',n_fracture=len(a),n_nonfracture=len(b),mean_fracture=a.mean(),mean_nonfracture=b.mean(),SD_fracture=a.std(ddof=1),SD_nonfracture=b.std(ddof=1),delta_mean=a.mean()-b.mean(),t_statistic=t,p_raw=p,legacy_raw_p_below_0_01=bool(p<.01) if np.isfinite(p) else None))
    f=stat_add_corrections(pd.DataFrame(out)); csv(f,'results/statistical_tests_brightness_confound.csv')
    return f

def manuscript_statistics(folds,targets):
    t,ci=stat_cv(folds); p,a=stat_primary(targets)
    status=dict(release=STAT_RELEASE,cv_t_pairs=len(t),cv_t_intervals=len(ci),ensemble_bootstrap_pairs=len(p),ablation_bootstrap_pairs=len(a),brightness_requested=RUN_BRIGHTNESS_TEST,brightness_complete=False,primary_and_legacy_tests_complete=True)
    if RUN_BRIGHTNESS_TEST:
        try: stat_brightness(folds); status['brightness_complete']=True
        except Exception:
            (OUT/'logs'/'brightness_statistics_error.txt').write_text(traceback.format_exc()); print('Brightness test incomplete; see brightness_statistics_error.txt',flush=True)
    status['complete']=status['primary_and_legacy_tests_complete'] and (not RUN_BRIGHTNESS_TEST or status['brightness_complete'])
    (OUT/'results'/'MANUSCRIPT_STATISTICS_README.txt').write_text('''Original manuscript (Table 2 and Evaluation/Statistical Significance): paired t-test on five fold AUROCs, Holm and Benjamini-Hochberg FDR over 15 pairs, nominal 95% Student t intervals, and brightness-confound check. All are reproduced as supplementary/exploratory analyses on the revised cohort. Overlapping training sets violate independence; t intervals/p-values and Cohen dz are not confirmatory. Undefined constant-difference tests stay NA (counted conservatively as p=1 for multiplicity). Primary comparisons: paired centered cluster bootstrap of fixed ensemble AUROCs on aligned held-out cases (5000 draws; approximate p; percentile unadjusted 95% delta CI); Holm and BH within each 15-pair cohort and across all 60 tests, with a separate 4-test ablation family. Prefer Holm-adjusted conclusions; BH is supplementary. MURA measures abnormality not fracture, study scores are pooled and clusters use patient grouping where known; image and study analyses are dependent. Screening groups are not verified patients. Intervals condition on fitted models and cannot quantify training randomness or ensure population representativeness. No significance is assumed in advance. Brightness test uses up to 40 development multiregion groups per class, one randomly selected image/group, with Student and Welch independent t-tests before/after actual full-input standardization; Holm and BH over 4 exploratory tests. Nonsignificance does not establish equivalence or absence of confounding. No test-set tuning. The legacy brightness sample differs from original paper and excludes original-source groups from direct source comparison. Prior external cohorts have been examined; results are retrospective. No significance test compares old and revised results because their cohorts and protocols differ.\n''')
    js(status,'logs/manuscript_statistics_status.json')
    print('MANUSCRIPT STATISTICS:',json.dumps(status),flush=True)
    return status


def save_kaggle_model_inventory():
    """Index verified artifacts; weights plus the supplied model factory are authoritative."""
    rows=[]
    for variant,name,k in expected_identities():
        ident=f'{variant}_{name}_fold{k}'
        marker=json.loads((OUT/'logs'/f'{ident}_complete.json').read_text())
        spec=json.loads((OUT/'logs'/f'{ident}_model_spec.json').read_text())
        rel=f'checkpoints/{ident}.weights.h5'
        hist=pd.read_csv(OUT/'logs'/f'{ident}_history.csv')
        native=f'checkpoints/{ident}.keras'
        rows.append(dict(model=name,variant=variant,fold=k,selected_stage=spec['selected'],
                         weights_file=rel,weights_sha256=marker['artifact_sha256'][rel],
                         size_MiB=(OUT/rel).stat().st_size/2**20,
                         native_keras_file=native if native in marker['artifact_sha256'] else '',
                         native_keras_sha256=marker['artifact_sha256'].get(native,''),
                         history_file=f'logs/{ident}_history.csv',
                         epoch_accuracy_available=bool('accuracy' in hist and 'val_accuracy' in hist and hist[['accuracy','val_accuracy']].notna().all().all()),
                         epochs_recorded=len(hist)))
    csv(pd.DataFrame(rows),'results/kaggle_saved_model_inventory.csv')
    (OUT/'MODEL_SAVING_README.txt').write_text(
        'All 40 verified model weights are in checkpoints/. Save the complete Kaggle output directory, '
        'including logs, audit, splits and predictions. The reports ZIP intentionally excludes large model weights. '
        'The supplied Python/notebook contains the exact model factory and preprocessing. For reconstruction use '
        'load_trained_model(name, fold, variant) after inference_init() in a compatible runtime. '
        'Raw radiographs need the original preprocessing before inference. Full native .keras export is optional '
        'and must be enabled before starting a new experiment, not changed within an existing training root. '
        'Fresh accuracy training uses a separate output root and never imports prior model runs. '
        'A Kaggle Save & Run All session must finish or preserve its output files to support later resume.\n')
    print('MODEL INVENTORY SAVED: 40 verified checkpoints',flush=True)

# ---------------- COMPUTATIONAL COMPLEXITY / CONTROLLED INFERENCE BENCHMARK ----------------
# This is a read-only extension over verified checkpoints. No training changes.
RUN_COMPLEXITY_PROFILE=True
COMPLEXITY_WARMUP=5
COMPLEXITY_REPEATS=30
COMPLEXITY_BATCH=16
COMPLEXITY_RELEASE='v45_complexity_v1'


def complexity_einsum_macs(equation,shapes):
    """Dense binary explicit Einstein contraction; count scalar multiply terms.
    Reject unsupported equations rather than assigning a misleading zero cost."""
    equation=equation.replace(' ','')
    if '->' not in equation or '...' in equation: raise ValueError('unsupported implicit/ellipsis Einsum')
    lhs,out=equation.split('->'); terms=lhs.split(',')
    if len(terms)!=2 or len(shapes)!=2: raise ValueError('expected binary Einsum')
    dims={}
    for term,shape in zip(terms,shapes):
        if len(term)!=len(shape) or len(set(term))!=len(term): raise ValueError('unsupported repeated axis or rank')
        for label,d in zip(term,shape):
            d=int(d)
            if d<=0: raise ValueError('nonpositive dimension')
            if label in dims and dims[label]!=d:
                if min(dims[label],d)!=1: raise ValueError('inconsistent Einstein dimension')
                dims[label]=max(dims[label],d)
            else: dims[label]=d
    if not set(out)<=set(dims) or len(set(out))!=len(out): raise ValueError('invalid output axes')
    # A contraction is a dot product for each output element. No contracted
    # axis means elementwise multiplication, which is not counted as a MAC.
    contracted=set(dims)-set(out)
    if not contracted: return 0
    if not contracted<=set(terms[0])&set(terms[1]): raise ValueError('single-operand reduction unsupported')
    return int(np.prod(list(dims.values()),dtype=object))


def complexity_op_macs(kind,inputs,output,attrs=None):
    """Static dense MACs of supported convolution/matmul/contraction operations."""
    attrs=attrs or {}; output=tuple(map(int,output)); elements=int(np.prod(output,dtype=object))
    if kind in ('Conv2D','Conv3D'):
        kernel=tuple(map(int,inputs[1])); return elements*int(np.prod(kernel[:-1],dtype=object))
    if kind=='DepthwiseConv2dNative':
        kernel=tuple(map(int,inputs[1])); return elements*kernel[0]*kernel[1]
    if kind in ('MatMul','BatchMatMul','BatchMatMulV2','BatchMatMulV3'):
        left=inputs[0]; trans=bool(attrs.get('transpose_a',attrs.get('adj_x',False)))
        return elements*int(left[-2] if trans else left[-1])
    if kind=='Einsum': return complexity_einsum_macs(attrs['equation'],inputs)
    raise ValueError('unhandled operation '+kind)


def complexity_trace(model,s):
    """Count dominant arithmetic directly on the actual fixed-shape inference graph.
    No frozen weight copy is required. Unknown/fused contractions are flagged."""
    @tf.function(input_signature=[tf.TensorSpec((1,s,s,3),tf.float32)],jit_compile=False,autograph=False)
    def forward(x): return model(x,training=False)
    concrete=forward.get_concrete_function(); rows=[]; unsupported=[]; excluded={}
    supported={'Conv2D','Conv3D','DepthwiseConv2dNative','MatMul','BatchMatMul','BatchMatMulV2','BatchMatMulV3','Einsum'}
    for op in concrete.graph.get_operations():
        typ=op.type
        if typ not in supported:
            excluded[typ]=excluded.get(typ,0)+1
            # Opaque function calls/control flow or fused contraction kernels may
            # conceal work; never label the arithmetic count exhaustive in that case.
            if (typ in {'If','StatelessIf','While','StatelessWhile','Case','StatelessCase'} or any(t in typ.lower() for t in ('partitionedcall','matmul','conv2d','conv3d','einsum','attention','xla','fused','dot'))) and typ not in {'FusedBatchNorm','FusedBatchNormV2','FusedBatchNormV3'}:
                # Avoid matching ordinary names such as LogicalIf by accident;
                # conservative warning is preferable to an unreported contraction.
                unsupported.append(dict(op=op.name,kind=typ,reason='opaque or uncounted potential arithmetic'))
            continue
        try:
            shapes=[tuple(t.shape.as_list()) for t in op.inputs]
            out=tuple(op.outputs[0].shape.as_list()); attrs={}
            for a in ('transpose_a','adj_x','equation'):
                try:
                    value=op.get_attr(a); attrs[a]=value.decode() if isinstance(value,bytes) else value
                except (ValueError,TypeError): pass
            macs=complexity_op_macs(typ,shapes,out,attrs)
            rows.append(dict(op=op.name,kind=typ,input_shapes=str(shapes),output_shape=str(out),MACs=macs,FLOPs_2MAC=2*macs))
        except Exception as exc:
            unsupported.append(dict(op=op.name,kind=typ,reason=str(exc)))
    total=sum(r['MACs'] for r in rows)
    if total<=0: unsupported.append(dict(op='graph',kind='graph',reason='no counted contraction'))
    return dict(counted_MACs=int(total),counted_FLOPs_2MAC=int(2*total),counted_GMACs=total/1e9,counted_GFLOPs_2MAC=2*total/1e9,
                counted_ops=len(rows),unresolved_ops=len(unsupported),dominant_count_complete=bool(total>0 and not unsupported),excluded_op_histogram=json.dumps(excluded,sort_keys=True)),rows,unsupported


def complexity_timing(model,x,device,warmup=COMPLEXITY_WARMUP,repeats=COMPLEXITY_REPEATS):
    """Fixed-shape graph-mode, device-resident inputs, synchronized output."""
    with tf.device(device):
        x=tf.convert_to_tensor(x,dtype=tf.float32)
        @tf.function(jit_compile=False,autograph=False)
        def infer(a): return model(a,training=False)
        for _ in range(warmup): _=np.asarray(infer(x))
        mem_device=device.lstrip('/'); baseline=peak=increment=np.nan; mem_error=''
        try:
            tf.config.experimental.reset_memory_stats(mem_device)
            baseline=float(tf.config.experimental.get_memory_info(mem_device)['current'])/2**20
        except Exception as exc: mem_error=str(exc)
        times=[]
        for _ in range(repeats):
            t=time.perf_counter(); _=np.asarray(infer(x)); times.append((time.perf_counter()-t)*1000)
        if not mem_error:
            try:
                peak=float(tf.config.experimental.get_memory_info(mem_device)['peak'])/2**20; increment=max(0.,peak-baseline)
            except Exception as exc: mem_error=str(exc)
    a=np.asarray(times,float); n=int(x.shape[0]);
    return dict(batch_size=n,repeats=repeats,warmup=warmup,batch_ms_mean=float(a.mean()),batch_ms_sd=float(a.std(ddof=1)),batch_ms_median=float(np.median(a)),batch_ms_p95=float(np.percentile(a,95)),ms_per_image_mean=float(a.mean()/n),images_per_second=float(n*1000/a.mean()),allocator_baseline_MiB=baseline,allocator_peak_MiB=peak,allocator_peak_increment_MiB=increment,memory_error=mem_error),times


def complexity_fold_inventory():
    rows=[]
    for v,n,k in expected_identities():
        ident=f'{v}_{n}_fold{k}'; d=json.loads((OUT/'logs'/f'{ident}_training.json').read_text()); spec=json.loads((OUT/'logs'/f'{ident}_model_spec.json').read_text()); h=pd.read_csv(OUT/'logs'/f'{ident}_history.csv')
        total=int(d['total_params']); p1=int(d['phase1_trainable']); p2=int(d['phase2_trainable']); selected=p2 if spec['selected']=='fine_tuned' else p1
        if not (0<=p1<=total and 0<=p2<=total): raise RuntimeError('Parameter count out of bounds '+ident)
        rows.append(dict(variant=v,model=n,fold=k,input_height=size_for(n),input_width=size_for(n),channels=3,selected_stage=spec['selected'],total_params=total,params_M=total/1e6,phase1_trainable=p1,phase1_nontrainable=total-p1,phase2_trainable=p2,phase2_nontrainable=total-p2,selected_trainable=selected,selected_nontrainable=total-selected,checkpoint_MiB=(OUT/'checkpoints'/f'{ident}.weights.h5').stat().st_size/2**20,train_seconds=float(d['train_seconds']),epochs_recorded=len(h),phase1_epochs=int(h.phase.eq('head_or_scratch').sum()),phase2_epochs=int(h.phase.eq('fine_tune').sum()),original_batch_ms_per_image=float(d['batch_ms_per_image'])))
    return pd.DataFrame(rows)


def complexity_summary(folds,profiles,timing):
    summary=[]
    for (v,n),g in folds.groupby(['variant','model'],sort=False):
        for col in ['total_params','phase1_trainable','phase2_trainable']:
            if g[col].nunique()!=1: raise RuntimeError('Architecture count varies across folds: '+str((v,n,col)))
        p=profiles[(profiles.variant==v)&(profiles.model==n)]
        t=timing[(timing.variant==v)&(timing.model==n)]
        r=dict(variant=v,model=n,folds=len(g),input_resolution=f'{int(g.input_height.iloc[0])}x{int(g.input_width.iloc[0])}',total_params=int(g.total_params.iloc[0]),params_M=float(g.params_M.iloc[0]),phase1_trainable=int(g.phase1_trainable.iloc[0]),phase2_trainable=int(g.phase2_trainable.iloc[0]),phase1_nontrainable=int(g.phase1_nontrainable.iloc[0]),phase2_nontrainable=int(g.phase2_nontrainable.iloc[0]),checkpoint_MiB_mean=float(g.checkpoint_MiB.mean()),checkpoint_MiB_sd=float(g.checkpoint_MiB.std()),all5_checkpoint_MiB=float(g.checkpoint_MiB.sum()),train_seconds_mean=float(g.train_seconds.mean()),train_seconds_sd=float(g.train_seconds.std()),train_seconds_total=float(g.train_seconds.sum()),epochs_mean=float(g.epochs_recorded.mean()),ensemble_params_total=int(g.total_params.sum()))
        if len(p)==1:
            for c in ['counted_GMACs','counted_GFLOPs_2MAC','dominant_count_complete','unresolved_ops','profile_status','device']:
                r[c]=p.iloc[0].get(c,np.nan)
            r['ensemble_GFLOPs_2MAC']=float(p.iloc[0].get('counted_GFLOPs_2MAC',np.nan))*len(g)
        for bs in [1,COMPLEXITY_BATCH]:
            z=t[t.batch_size==bs]
            if len(z)==1:
                for c in ['batch_ms_median','batch_ms_p95','ms_per_image_mean','images_per_second','allocator_baseline_MiB','allocator_peak_MiB','allocator_peak_increment_MiB']:
                    r[f'b{bs}_{c}']=z.iloc[0][c]
        summary.append(r)
    return pd.DataFrame(summary)


def complexity_figures(summary):
    folder=OUT/'figures'/'computational_complexity'; folder.mkdir(parents=True,exist_ok=True)
    full=summary[summary.variant.eq('full')]
    measures=[('params_M','Parameters (million)',True),('counted_GFLOPs_2MAC','Counted MAC-based GFLOPs / image',True),('checkpoint_MiB_mean','Checkpoint size (MiB)',True),('train_seconds_mean','Training time / fold (s)',False),('b1_batch_ms_median','Batch-1 median latency (ms)',True),(f'b{COMPLEXITY_BATCH}_images_per_second',f'Batch-{COMPLEXITY_BATCH} throughput (images/s)',False),('b1_allocator_peak_MiB','Batch-1 TF allocator peak (MiB)',False)]
    for col,label,logscale in measures:
        if col not in full: continue
        z=full[['model',col]].dropna(); z=z[np.isfinite(z[col]) & (z[col]>0)]
        if col=='counted_GFLOPs_2MAC' and 'dominant_count_complete' in full: z=z[z.model.isin(full.loc[full.dominant_count_complete.eq(True),'model'])]
        if z.empty: continue
        fig,ax=plt.subplots(figsize=(7,4)); ax.bar(z.model,z[col]); ax.set_ylabel(label); ax.tick_params(axis='x',rotation=25)
        if logscale: ax.set_yscale('log')
        ax.grid(axis='y',alpha=.2); fig.tight_layout(); fig.savefig(folder/f'{col}.png',dpi=220); plt.close(fig)
    # Performance-cost scatter: both metrics use saved results; no test-based selection.
    extended=OUT/'results'/'extended_ensemble_diagnostic_metrics.csv'
    if extended.is_file():
        m=pd.read_csv(extended); m=m[(m.variant=='full') & (m.dataset=='fracatlas')][['model','AUROC']]
        z=full.merge(m,on='model',validate='one_to_one'); z=z[np.isfinite(z.params_M)&np.isfinite(z.AUROC)&(z.params_M>0)]
        if not z.empty:
            fig,ax=plt.subplots(figsize=(7,4)); ax.scatter(z.params_M,z.AUROC)
            for r in z.itertuples(): ax.annotate(r.model,(r.params_M,r.AUROC),xytext=(4,4),textcoords='offset points',fontsize=8)
            ax.set(xscale='log',xlabel='Parameters (million), single model',ylabel='FracAtlas ensemble AUROC',title='Descriptive performance–parameter trade-off'); ax.grid(alpha=.2); fig.tight_layout(); fig.savefig(folder/'fracatlas_AUROC_vs_params.png',dpi=220); plt.close(fig)


def computational_complexity(folds):
    inventory=complexity_fold_inventory(); csv(inventory,'results/complexity_all_fold_parameters_training.csv')
    profile_rows=[]; timing_rows=[]; op_rows=[]; unsupported_rows=[]; latency_rows=[]; errors=[]
    status=dict(requested=True,complete=False,architecture_profiles_expected=len(VARIANTS['full'])+len(VARIANTS['minimal']),parameter_inventory_complete=len(inventory)==40)
    try:
        inference_init(); devices=tf.config.list_logical_devices('GPU'); device='/GPU:0' if devices else '/CPU:0'
        physical=tf.config.list_physical_devices('GPU'); details=tf.config.experimental.get_device_details(physical[0]) if physical else {}
        js(dict(release=COMPLEXITY_RELEASE,device=device,device_name=details.get('device_name',platform.processor()),tensorflow=tf.__version__,keras=keras.__version__,keras_hub=kh.__version__,mixed_precision_policy=str(keras.mixed_precision.global_policy()),batch_sizes=[1,COMPLEXITY_BATCH],warmup=COMPLEXITY_WARMUP,repeats=COMPLEXITY_REPEATS,graph_mode=True,jit_compile=False),'logs/complexity_environment.json')
        for v,names in VARIANTS.items():
            for n in names:
                ident=f'{v}_{n}_fold1'; key=dict(variant=v,model=n,fold=1); model=None
                try:
                    keras.backend.clear_session(); gc.collect()
                    with tf.device(device): model=load_trained_model(n,1,v)
                    inv=inventory[(inventory.variant==v)&(inventory.model==n)&(inventory.fold==1)].iloc[0]
                    if model.count_params()!=int(inv.total_params) or sum(int(np.prod(w.shape)) for w in model.trainable_weights)!=int(inv.selected_trainable): raise RuntimeError('Live parameter count mismatch')
                    f=load_pred(n,1,v,'outer_cv'); d=folds[0][2].iloc[:BATCH].reset_index(drop=True).copy()
                    if not f.path.iloc[:len(d)].reset_index(drop=True).equals(d.path) or not np.array_equal(f.y.iloc[:len(d)],d.y): raise RuntimeError('Profile reference alignment failed')
                    for r in d.itertuples():
                        if sha(r.path)!=r.sha256: raise RuntimeError('Profile reference source changed: '+r.path)
                    d['cache_path']=[cache_image(r,v)[0] for r in d.itertuples()]; x,_=next(iter(dataset(d,n,v)))
                    if not np.allclose(np.asarray(model(x,training=False)).reshape(-1),f.prob.iloc[:len(d)],atol=1e-5,rtol=1e-5): raise RuntimeError('Profile checkpoint predictions disagree')
                    with tf.device(device): arithmetic,ops,unknown=complexity_trace(model,size_for(n))
                    profile_rows.append(dict(**key,device=device,profile_status='counted' if arithmetic['dominant_count_complete'] else 'partial',**arithmetic))
                    op_rows.extend(dict(**key,**r) for r in ops); unsupported_rows.extend(dict(**key,**r) for r in unknown)
                    if len(x)<COMPLEXITY_BATCH: raise RuntimeError('Insufficient reference batch for controlled timing')
                    for bs in [1,COMPLEXITY_BATCH]:
                        record,raw=complexity_timing(model,x[:bs],device); timing_rows.append(dict(**key,device=device,**record))
                        latency_rows.extend(dict(**key,batch_size=bs,repeat=i+1,batch_ms=t) for i,t in enumerate(raw))
                    print('COMPLEXITY',ident,arithmetic['counted_GFLOPs_2MAC'],'counted GFLOPs; complete dominant count:',arithmetic['dominant_count_complete'],flush=True)
                except Exception:
                    errors.append(dict(**key,error=traceback.format_exc())); print('COMPLEXITY PROFILE INCOMPLETE:',ident,flush=True)
                finally:
                    del model; keras.backend.clear_session(); gc.collect()
                    # Incremental output for interrupted Kaggle sessions.
                    csv(pd.DataFrame(profile_rows,columns=None if profile_rows else ['variant','model','fold','profile_status']),'results/complexity_graph_profiles.csv')
                    csv(pd.DataFrame(timing_rows,columns=None if timing_rows else ['variant','model','fold','batch_size']),'results/complexity_inference_benchmarks.csv')
                    js(errors,'logs/complexity_errors.json')
    except Exception:
        errors.append(dict(error=traceback.format_exc())); js(errors,'logs/complexity_errors.json')
    profiles=pd.DataFrame(profile_rows,columns=None if profile_rows else ['variant','model','fold','profile_status','dominant_count_complete']); timing=pd.DataFrame(timing_rows,columns=None if timing_rows else ['variant','model','fold','batch_size'])
    csv(profiles,'results/complexity_graph_profiles.csv'); csv(timing,'results/complexity_inference_benchmarks.csv'); csv(pd.DataFrame(op_rows,columns=None if op_rows else ['variant','model','fold','op','kind','MACs','FLOPs_2MAC']),'results/complexity_graph_operation_counts.csv'); csv(pd.DataFrame(unsupported_rows,columns=None if unsupported_rows else ['variant','model','fold','op','kind','reason']),'results/complexity_unresolved_operations.csv'); csv(pd.DataFrame(latency_rows,columns=None if latency_rows else ['variant','model','fold','batch_size','repeat','batch_ms']),'results/complexity_latency_repeats.csv')
    summary=complexity_summary(inventory,profiles,timing); csv(summary,'results/computational_complexity_summary.csv')
    # Join numerical performance with resource cost for manuscript trade-off discussion.
    p=OUT/'results'/'extended_ensemble_diagnostic_metrics.csv'
    if p.is_file():
        perf=pd.read_csv(p); cols=['variant','model','dataset','AUROC','accuracy','F1','MCC','mIoU_classification']; perf=perf[[c for c in cols if c in perf.columns]]
        tradeoff=perf.merge(summary,on=['variant','model'],validate='many_to_one'); csv(tradeoff,'results/performance_complexity_tradeoff.csv')
    complexity_figures(summary)
    expected=status['architecture_profiles_expected']; status.update(profiles_generated=len(profiles),fully_counted_dominant_profiles=int(profiles.dominant_count_complete.eq(True).sum()),timing_records=len(timing),memory_records=int(timing.allocator_peak_MiB.notna().sum()) if 'allocator_peak_MiB' in timing else 0,errors=len(errors))
    status['complete']=status['parameter_inventory_complete'] and status['fully_counted_dominant_profiles']==expected and len(timing)==expected*2 and not errors
    js(errors,'logs/complexity_errors.json'); js(status,'logs/complexity_status.json')
    (OUT/'results'/'COMPUTATIONAL_COMPLEXITY_README.txt').write_text('''Parameters: exact model.count_params() and actual phase trainable weight counts from each training log; selected checkpoint counts independently checked for Fold 1. Nontrainable = total minus trainable (includes nontrainable state). Checkpoint size is actual MiB (2^20 bytes), not theoretical parameter storage. Training time is the recorded two-phase fit/selection duration including validation and intermediate predictions, excluding final evaluation; mean/SD across five folds, and actual epoch counts reported. Existing historical batch timing is retained separately. Inference benchmark: fixed Fold 1 for each of six main architectures and two ablation variants; actual verified radiograph inputs, device-resident, graph mode, training=False, JIT disabled, 5 warm-up calls and 30 synchronized forward calls per batch size (1 and 16). Median, p95, mean and SD wall latency, throughput and amortized per-image latency; includes output transfer/synchronization, excludes disk IO and external preprocessing, tracing/warm-up. Single selected device, not multi-GPU throughput. GPU memory: TensorFlow allocator current after warm-up and peak during timed inference, MiB; peak increment is above baseline, not whole-device usage, not training peak; unsupported APIs yield NA with error. FLOPs: static inference graph at batch 1, dense Conv2D/Conv3D, depthwise convolution, MatMul/BatchMatMul and explicit binary Einsum contraction MACs; convention one MAC=2 FLOPs. This is an estimate of dominant contraction arithmetic, not exhaustive hardware FLOPs; excludes bias, elementwise ops, softmax, activation, normalization, pooling, data movement, augmentation disabled during inference and all preprocessing outside model. Counts use actual 224x224 inputs except InceptionV3 299x299. Unresolved/fused/opaque operations are logged and partial arithmetic counts explicitly flagged; do not report them as complete. Attention contractions are counted when represented by supported matmul/Einsum operations. Ensemble arithmetic and parameter storage are sums over five members (assuming same architecture), not measured ensemble latency or peak memory. Performance/resource table joins ensemble accuracy/AUROC with both single-model resource costs and summed ensemble arithmetic/storage; no selection on external test. No theoretical training FLOPs or unmeasured training peak VRAM are claimed. Device/software metadata and per-operation counts saved for reproduction. Complexity comparisons describe this implementation and hardware, not general clinical suitability.\n''')
    print('COMPUTATIONAL COMPLEXITY STATUS:',json.dumps(status),flush=True)
    return status


def integrated_main():
    if AUDIT_ONLY:
        main(); return
    if not RUN_ABLATION: raise RuntimeError('The approved complete benchmark requires all 40 runs')
    restore_resume()
    count=marker_count()
    print('INTEGRATED PIPELINE',INTEGRATED_RELEASE,'| mode:',EXECUTION_MODE,'| saved markers:',count,'/40',flush=True)
    if count<40:
        if EXECUTION_MODE=='REPORTS_ONLY': raise RuntimeError(f'Only {count}/40 completion markers available. Restore saved output; training is disabled.')
        main()
    if marker_count()!=40: raise RuntimeError('All 40 runs are required before final reporting')
    folds,cal,targets=saved_protocol()
    verify_completed_artifacts(folds,targets)
    save_kaggle_model_inventory()
    if FORCE_REBUILD_REPORTS or not core_reports_present():
        print('Rebuilding core reports from saved predictions (no training).',flush=True)
        report(folds,cal,targets,VARIANTS)
        rs=json.loads((OUT/'logs/report_status.json').read_text())
        js(dict(audit_sha256=EXPECTED_AUDIT_SHA256,split_sha256=EXPECTED_SPLIT_SHA256,planned_runs=40,completed_runs=40,status='core_complete_occlusion_pending' if RUN_OCCLUSION else 'complete',**rs),'logs/run_status.json')
    else: print('Core reports already saved; retaining original tables.',flush=True)
    if not (OUT/'results/REVIEWER_EVIDENCE_README.txt').is_file(): write_reviewer_notes()
    js(dict(integration=INTEGRATED_RELEASE,training_release=RELEASE_ID,mode=EXECUTION_MODE,verified_runs=40,approved_audit=EXPECTED_AUDIT_SHA256,approved_split=EXPECTED_SPLIT_SHA256),'logs/integrated_pipeline.json')
    try:
        statistical_status=manuscript_statistics(folds,targets)
    except Exception:
        (OUT/'logs'/'manuscript_statistics_error.txt').write_text(traceback.format_exc())
        statistical_status=dict(complete=False,error='logs/manuscript_statistics_error.txt'); js(statistical_status,'logs/manuscript_statistics_status.json')
        print('Manuscript statistics incomplete; original core reports preserved.',flush=True)
    complexity_status=dict(requested=RUN_COMPLEXITY_PROFILE,complete=False)
    if RUN_COMPLEXITY_PROFILE:
        try: complexity_status=computational_complexity(folds)
        except Exception:
            (OUT/'logs'/'complexity_fatal_error.txt').write_text(traceback.format_exc())
            complexity_status=dict(requested=True,complete=False,error='logs/complexity_fatal_error.txt'); js(complexity_status,'logs/complexity_status.json')
            print('Complexity profiling incomplete; trained models and core reports preserved.',flush=True)
    archive_reports()
    if RUN_OCCLUSION:
        if FORCE_REBUILD_OCCLUSION or not occlusion_reports_present():
            # Save core archive first; a GPU or rendering failure must not destroy it.
            archive_reports()
            try: recovery()
            except Exception:
                (OUT/'logs/occlusion_integrated_error.txt').write_text(traceback.format_exc())
                status=verified_core_status(); status.update(status='core_complete_occlusion_failed',occlusion_requested=True,occlusion_complete=False); js(status,'logs/run_status.json')
                js(dict(core_statistics_complete=True,occlusion_requested=True,occlusion_complete=False),'logs/report_status.json')
                print('Occlusion failed; core statistics preserved. Inspect logs/occlusion_integrated_error.txt.',flush=True)
        else: print('Occlusion already complete; retaining verified report files.',flush=True)
    else:
        status=verified_core_status(); status.update(status='complete',occlusion_requested=False); js(status,'logs/run_status.json')
    archive_reports()  # preserve existing reports before optional extensions
    try:
        extra_reports(targets)
    except Exception:
        (OUT/'logs/extended_diagnostics_error.txt').write_text(traceback.format_exc())
        st=verified_core_status(); st.update(extended_diagnostics_complete=False,advanced_explainability_complete=False,status='core_complete_extended_diagnostics_failed'); js(st,'logs/run_status.json')
        print('Extended reporting failed; original results preserved.',flush=True)
    st=verified_core_status(); st['manuscript_statistics_complete']=bool(statistical_status.get('complete')); st['manuscript_statistics_status']='logs/manuscript_statistics_status.json'
    if not st['manuscript_statistics_complete']:
        st['status']='core_complete_manuscript_statistics_pending' if st.get('status')=='complete' else st.get('status','core_complete')+'_and_manuscript_statistics_pending'
    st['complexity_requested']=RUN_COMPLEXITY_PROFILE; st['complexity_complete']=bool(complexity_status.get('complete'))
    if RUN_COMPLEXITY_PROFILE:
        st['complexity_status']='logs/complexity_status.json'
        try:
            cp=OUT/'results'/'computational_complexity_summary.csv'; ep=OUT/'results'/'extended_ensemble_diagnostic_metrics.csv'
            if cp.is_file() and ep.is_file():
                c=pd.read_csv(cp); e=pd.read_csv(ep); cols=['variant','model','dataset','AUROC','accuracy','F1','MCC','mIoU_classification']; csv(e[[x for x in cols if x in e.columns]].merge(c,on=['variant','model'],validate='many_to_one'),'results/performance_complexity_tradeoff.csv'); complexity_figures(c)
        except Exception:
            (OUT/'logs'/'complexity_tradeoff_error.txt').write_text(traceback.format_exc()); st['complexity_complete']=False
        if not st['complexity_complete']: st['status']='core_complete_complexity_pending' if st.get('status')=='complete' else st.get('status','core_complete')+'_and_complexity_pending'
    js(st,'logs/run_status.json')
    archive_reports()
    print('FINAL STATUS:',(OUT/'logs/run_status.json').read_text(),flush=True)

if __name__=='__main__':
    try: integrated_main()
    except Exception:
        (OUT/'logs'/'integrated_fatal_error.txt').write_text(traceback.format_exc())
        # Preserve earlier successful training/report status and artifacts.
        js(dict(status='failed',completed_markers=marker_count(),error_log='logs/integrated_fatal_error.txt'),'logs/integrated_execution_error.json')
        raise

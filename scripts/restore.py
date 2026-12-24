"""Restore exact COCO splits or model binaries from manually downloaded or mounted Drive files."""
import argparse, csv, hashlib, shutil, zipfile
from pathlib import Path
from verify import ROOT, read, sha

def transfer(target, data, digest):
    if hashlib.sha256(data).hexdigest()!=digest:raise ValueError(f'Checksum mismatch for {target}')
    if target.exists():
        if sha(target)!=digest:raise FileExistsError(target)
        return
    target.parent.mkdir(parents=True,exist_ok=True)
    with target.open('xb') as stream:stream.write(data)

def find(src,name,digest):
    for p in src.rglob(name):
        if p.is_file() and sha(p)==digest:return p
    raise FileNotFoundError(f'Missing {name} with SHA-256 {digest}. See models/drive-inventory.tsv')
def restore(src,n):
    with (ROOT/'models/drive-inventory.tsv').open() as f:
        entries=sorted((r['Drive path'].split('/')[-1],r['Drive SHA-256']) for r in csv.DictReader(f,delimiter='\t')
                       if (n=='80' and r['Drive path'].endswith('Wildlife_Occlusion_80_COCO.zip')) or
                       (r['Drive path'].startswith(n+'/') and '.zip.part' in r['Drive path']))
    if len(entries)!={'399':2,'400':6,'80':1}[n]:raise ValueError('Incomplete archive list')
    import tempfile
    dest=ROOT/'datasets'/('occlusion_test_80' if n=='80' else 'phase2_'+n)
    with tempfile.TemporaryFile() as tmp:
        for file,digest in entries:
            with find(src,file,digest).open('rb') as h:shutil.copyfileobj(h,tmp)
        with zipfile.ZipFile(tmp) as z,(ROOT/'datasets/files.tsv').open() as f:
            for row in list(csv.reader(f,delimiter='\t'))[1:]:
                if row[0]==n:
                    path=row[1]+'/'+row[2]
                    transfer(dest/path,z.read(path),row[-1])
    print('Restored',n)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('item',choices=['399','400','80','small399','small400','medium399','medium400'])
    p.add_argument('--file',default='last_ema.pth')
    args=p.parse_args()
    if args.item.isdigit():restore(args.source,args.item)
    else:
        name=args.item
        info=read(ROOT/'models'/(name[:-3]+'_'+name[-3:])/'manifest.json')[args.file]
        dst=ROOT/'downloads'/(name+'-'+args.file)
        inp=find(args.source,args.file,info['sha256'])
        transfer(dst,inp.read_bytes(),info['sha256'])
        print('Verified',dst)

"""Audit a clone with the Python standard library. Run without -O."""
import csv,hashlib,json,re
from pathlib import Path
from collections import defaultdict,Counter
ROOT=Path(__file__).resolve().parents[1]
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def read(f):return json.loads(f.read_bytes())
def audit():
    if not __debug__:raise RuntimeError('Assertions are required')
    folders={k:ROOT/'datasets'/('phase2_'+k if k!='80' else 'occlusion_test_80') for k in ('399','400','80')}
    table={}
    with (ROOT/'datasets/files.tsv').open() as f:
        for k,s,name,w,h,count,size,digest in list(csv.reader(f,delimiter='\t'))[1:]:
            table[k,s,name]=(int(w),int(h),int(count),int(size),digest)
    sets={};total=0
    for k,sizes in [('399',[399,113,113]),('400',[1796,224,224]),('80',[80])]:
        for s,num in zip(['test'] if k=='80' else ['train','valid','test'],sizes):
            folder=folders[k]/s
            data=read(folder/'_annotations.coco.json')
            assert {c['id']:c['name'] for c in data['categories']}==dict(enumerate(['clouded_monitor','common_emerald_dove','white_crested_laughingthrush','spotted_dove'],1))
            assert len(data['images'])==len(list(folder.glob('*.jpg')))==num
            items=defaultdict(list)
            for a in data['annotations']:
                assert 1<=a['category_id']<=4
                items[a['image_id']].append([a['category_id'],*[round(v,3) for v in a['bbox']]])
            assert set(items)<={i['id'] for i in data['images']}
            records={}
            for i in data['images']:
                f=folder/i['file_name'];b=sorted(items[i['id']]);digest=sha(f)
                assert (i['width'],i['height'],len(b),f.stat().st_size,digest)==table[k,s,f.name],f
                for _,x,y,w,h in b: assert min(x,y)>=-.002 and min(w,h)>0 and x+w<=i['width']+.002 and y+h<=i['height']+.002
                records[digest]=b
            assert len(records)==num
            sets[k,s]=records;total+=num
            print(k,s,num,'photos,',sum(not v for v in records.values()),'empty labels')
    assert total==len(table)
    assert all(sets['400','test'].get(k)==v for k,v in sets['399','test'].items())
    held={r['source_sha256'] for r in read(folders['80']/'sources.json')}
    for k in ['399','400']:
        members=read(folders[k]/'membership.json')
        assert not held.intersection(r['source_sha256'] for r in members)
        assert not set(sets[k,'test']).intersection(set(sets[k,'train'])|set(sets[k,'valid']))
        for r in members:
            if k=='400' and r['split']=='train':assert sha(folders[k]/'originals'/r['file_name'])==r['source_gallery_sha256']
    for f in (ROOT/'galleries').rglob('*.html'):
        for path in re.findall(r'\b(?:href|src)="([^"]+)"',f.read_text()):
            if not path.startswith(('http','#','data:','$','{')) and "'" not in path: assert (f.parent/path).exists(),(f,path)
    for f in (ROOT/'galleries').rglob('photos.js'):
        for x in json.loads(f.read_text().split('=',1)[1].strip().rstrip(';')): assert (f.parent/x['path']).is_file(),x
    print('Checked',total,'image entries, 113 shared labels, source separation and gallery paths.')
if __name__=='__main__':audit()

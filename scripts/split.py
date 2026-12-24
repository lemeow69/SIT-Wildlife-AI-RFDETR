"""Restore the frozen split rather than reassigning photo groups randomly."""
import csv, argparse, shutil
from verify import ROOT,read,sha,Path
from collections import Counter

def prepare(run,output):
    source=ROOT/'datasets'/('phase2_'+run)
    rows=read(source/'membership.json')
    entries={r['file_name']:r for r in rows}
    checksums=read(source/'file_checksums.json')
    splits={}
    for row in rows:
        for group in (row['group_id'],row['source_sha256']):
            if group and splits.setdefault(group,row['split'])!=row['split']:
                raise ValueError('Cross-split source group '+group)
        if row['split']!='train' and row['augmented']:raise ValueError('Altered holdout')
    output.mkdir(exist_ok=False,parents=True)
    for split in ['train','valid','test']:
        folder=output/split;folder.mkdir()
        gt=source/split/'_annotations.coco.json'
        shutil.copyfile(gt,folder/gt.name)
        names=[r['file_name'] for r in read(gt)['images']]
        for name in names:
            key=split+'/'+name
            assert entries[name]['split']==split and sha(source/key)==checksums[key]
            shutil.copyfile(source/key,folder/name)
        print(split,len(names),Counter(entries[n]['kind'] for n in names))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('dataset',choices=['399','400'])
    p.add_argument('output',type=Path)
    a=p.parse_args()
    prepare(a.dataset,a.output)

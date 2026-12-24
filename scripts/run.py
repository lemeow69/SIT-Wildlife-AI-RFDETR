"""Portable RF-DETR training, held-out evaluation and single-image inference."""
import argparse,hashlib,json,os,subprocess,sys
from pathlib import Path
from importlib.metadata import version
import metrics
from verify import ROOT,read,sha

class Files:
    def __init__(self,path):self.path=path
    def read(self,name):return (self.path/name).read_bytes()

def get_weights(name,custom):
    if custom:return custom.resolve()
    filename=name+'-last_ema.pth'
    path=ROOT/'downloads'/filename
    path.parent.mkdir(exist_ok=True)
    ref=read(ROOT/'models'/(name[:-3]+'_'+name[-3:])/'manifest.json')['last_ema.pth']
    if not path.exists():
        subprocess.run(['gh','release','download','phase2-v1','--repo','lemeow69/SIT-Wildlife-AI-RFDETR','-p',filename,'-D',str(path.parent)],check=True)
    if sha(path)!=ref['sha256']:raise ValueError('Wrong SHA-256 for '+filename)
    return path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['config','download','train','evaluate','predict'])
    p.add_argument('name',choices=['small399','medium399','small400','medium400'])
    p.add_argument('--output',type=Path)
    p.add_argument('--resume',type=Path,help='Trusted full .ckpt for the same run')
    p.add_argument('--weights',type=Path,help='Trusted custom EMA file for evaluation or prediction')
    p.add_argument('--image',type=Path)
    p.add_argument('--threshold',type=float,default=.5)
    p.add_argument('--device',default='cuda')
    p.add_argument('--test',choices=['common','occlusion','native'],default='common')
    a=p.parse_args()
    n=a.name[-3:];dataset=ROOT/'datasets'/('phase2_'+n)
    settings=read(ROOT/'configs'/('run'+n+'.json'))
    if a.action=='config':print(json.dumps(settings,indent=2));return
    if a.action=='download':print(get_weights(a.name,None));return
    if version('rfdetr')!='1.11.2':p.error('Install rfdetr==1.11.2 first')
    import torch
    from rfdetr import RFDETRSmall,RFDETRMedium
    cls=RFDETRSmall if a.name.startswith('small') else RFDETRMedium
    if a.action=='train':
        if not a.output or a.weights:p.error('Use a new --output and optionally --resume for training')
        if not torch.cuda.is_available():p.error('Training requires a CUDA runtime')
        if a.resume:
            if not a.resume.is_file() or a.resume.suffix!='.ckpt':p.error('Expected a trusted resume checkpoint')
            settings['resume']=str(a.resume.resolve())
        a.output.mkdir(exist_ok=False,parents=True)
        torch.manual_seed(42);torch.cuda.manual_seed_all(42)
        model=cls(resolution=640,gradient_checkpointing=True)
        model.train(dataset_dir=str(dataset),output_dir=str(a.output.resolve()),**settings)
        return
    weights=get_weights(a.name,a.weights)
    model=cls.from_checkpoint(weights,trust_checkpoint=True,resolution=640,device=a.device)
    if a.action=='predict':
        from PIL import Image
        if not a.image:p.error('Supply --image')
        with Image.open(a.image) as im:
            det=model.predict(im.convert('RGB'),threshold=a.threshold,shape=(640,640))
        print(json.dumps([dict(label=metrics.NAMES[int(c)],score=float(s),xyxy=b.tolist()) for b,s,c in zip(det.xyxy,det.confidence,det.class_id) if 0<=c<4],indent=2))
        return
    if not a.output:p.error('Supply --output for evaluation')
    if a.test=='common':dataset=ROOT/'datasets/phase2_399'
    if a.test=='occlusion':dataset=ROOT/'datasets/occlusion_test_80'
    truth=read(dataset/'test/_annotations.coco.json')
    kinds=({i['file_name']:'occlusion' for i in truth['images']} if a.test=='occlusion' else
           {r['file_name']:r['kind'] for r in read(dataset/'membership.json') if r['split']=='test'})
    metrics.CONFIDENCE=a.threshold
    a.output.mkdir(parents=True,exist_ok=False)
    score,boxes=metrics.evaluate(model,Files(dataset),kinds,len(kinds),average_precision=a.test!='occlusion')
    metrics.write_json(a.output/'scores.json',dict(model=a.name,test=a.test,confidence=a.threshold,weights_sha256=sha(weights),scores=score))
    metrics.write_json(a.output/'boxes.json',boxes)
if __name__=='__main__':main()

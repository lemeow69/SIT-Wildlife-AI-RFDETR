"""Check published comparison totals, confidence changes and occlusion recall."""
import gzip,json
from pathlib import Path
from verify import ROOT,read
from metrics import operating_metrics
def main():
    report=read(ROOT/'results/thresholds.json')
    expected={'small399':(16,8,3,27),'medium399':(12,9,2,20),'small400':(4,3,1,5),'medium400':(4,3,2,7)}
    for model,values in expected.items():
        scores=report[model]
        assert tuple(scores[t]['overall'][k] for t in ('0.50','0.80') for k in ('fp','fn'))==values
        assert all(x['fp_boxes']==0 for x in scores['0.80']['negative_images'].values())
    gt=read(ROOT/'datasets/occlusion_test_80/test/_annotations.coco.json')
    for name,p,r in [('small399',83.16,82.50),('medium399',79.62,78.75)]:
        with gzip.open(ROOT/f'results/predictions/{name}-occlusion.json.gz') as f:boxes=json.load(f)
        a,_,_=operating_metrics(gt,boxes,{im['file_name']:'occlusion' for im in gt['images']})
        assert round(a['precision']*100,2)==p and round(a['recall']*100,2)==r
    print('Confirmed threshold totals, and the two saved 399 occlusion prediction sets.')
if __name__=='__main__':main()

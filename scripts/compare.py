"""Recompute the common 113-photo scores without a GPU or model weights."""
from pathlib import Path
from contextlib import redirect_stdout
from collections import Counter
import json, io, gzip, argparse
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from verify import ROOT,read
import metrics
from metrics import MAX_DETECTIONS, NAMES, operating_metrics

def score(truth, predictions, kinds):
    ids = {r["id"] for r in truth["images"]}
    assert {p["image_id"] for p in predictions} == ids
    assert all(1 <= p["category_id"] <= len(NAMES) and 0 <= p["score"] <= 1 for p in predictions)
    assert max(Counter(p["image_id"] for p in predictions).values()) <= MAX_DETECTIONS
    overall, per_class, negatives = operating_metrics(truth, predictions, kinds)
    with redirect_stdout(io.StringIO()):
        actual = COCO()
        actual.dataset = truth
        actual.createIndex()
        # COCO may add metadata to its result rows. Keep the saved rows reusable.
        evaluator = COCOeval(actual, actual.loadRes([dict(p) for p in predictions]), "bbox")
        evaluator.params.maxDets = [1, 10, MAX_DETECTIONS]
        evaluator.evaluate()
        evaluator.accumulate()
    precision = evaluator.eval["precision"][:, :, :, 0, -1]
    recall = evaluator.eval["recall"][:, :, 0, -1]

    def average(values):
        valid = values[values >= 0]
        assert valid.size
        return float(valid.mean())

    overall.update(mAP_50_95=average(precision), mAP_50=average(precision[0]),
                   mAP_75=average(precision[5]), mAR=average(recall))
    for i, name in enumerate(NAMES):
        per_class[name].update(AP_50_95=average(precision[:, :, i]), AR=average(recall[:, i]))
    assert overall["tp"] + overall["fn"] == len(truth["annotations"])
    return {"images": len(ids), "boxes": len(truth["annotations"]), "overall": overall,
            "by_species": per_class, "negative_images": negatives}



def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,help='Optional unused destination JSON')
    args=parser.parse_args()
    base=ROOT/'datasets/phase2_399'
    truth=read(base/'test/_annotations.coco.json')
    truth.setdefault('info',{})
    kinds={r['file_name']:r['kind'] for r in read(base/'membership.json') if r['split']=='test'}
    baseline=read(ROOT/'results/common113.json')['models']
    summary={}
    for name,ref in baseline.items():
        with gzip.open(ROOT/f'results/predictions/{name}.json.gz','rt') as stream:
            boxes=json.load(stream)
        metrics.CONFIDENCE=.50
        full=score(truth,boxes,kinds)
        for field in ('overall','by_species','negative_images'):
            for group,row in (full[field].items() if field!='overall' else [('all',full[field])]):
                expected=ref[field] if group=='all' else ref[field][group]
                for key,value in row.items():
                    if abs(value-expected[key])>1e-7:raise ValueError((name,group,key,value,expected[key]))
        metrics.CONFIDENCE=.80
        overall,species,negative=operating_metrics(truth,boxes,kinds)
        summary[name]={'0.50':full,'0.80':dict(overall=overall,by_species=species,negative_images=negative)}
        print(name, 'mAP',round(full['overall']['mAP_50_95'],4),'FP/FN',
              [(t,x['overall']['fp'],x['overall']['fn']) for t,x in summary[name].items()])
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        with args.output.open('x') as f:json.dump(summary,f,indent=2)
if __name__=='__main__':main()

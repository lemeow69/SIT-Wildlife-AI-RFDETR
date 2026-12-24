"""Replay the exact offline transforms on the prepared originals, outside the training folders."""
import io,json,math,random,hashlib,argparse
from pathlib import Path
from PIL import Image,ImageEnhance
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
SEED=42
SIZE=640
DARK={"night_consistent_colour","new_colour_flash_night_consistent","dim_colour_screen","uncertain"}
def lighting(row):
    label = (row.get("lighting_inventory_category") or row.get("lighting_note") or "").lower()
    if label.startswith(("night", "new_colour_flash")):
        return "night"
    if label.startswith("dim"):
        return "dim"
    if label == "uncertain":
        return "unknown"
    return "day"


def gentle(image, boxes, row, variant):
    dark = lighting(row) != "day"
    rng = random.Random(f'{SEED}:{row["source_id"]}:{variant}')
    direction = random.Random(f'{SEED}:{row["source_id"]}').choice((-1, 1))
    angle_range = (1, 3) if dark else (1.5, 5)
    angle = round(rng.uniform(*angle_range) * direction * (1 if variant == 1 else -1), 4)
    saturation = round(rng.uniform(0.96, 1.04), 4) if row["species"] and not dark else 1.0
    cos, sin = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    scale = 1 / (abs(cos) + abs(sin))
    center = SIZE / 2
    a, b = cos / scale, -sin / scale
    d, e = sin / scale, cos / scale
    updated = image.transform(
        (SIZE, SIZE), Image.Transform.AFFINE,
        (a, b, center * (1 - a - b), d, e, center * (1 - d - e)),
        resample=Image.Resampling.BICUBIC, fillcolor=(0, 0, 0),
    )
    if saturation != 1:
        updated = ImageEnhance.Color(updated).enhance(saturation)
    forward = scale * np.array([[cos, sin], [-sin, cos]])
    result_boxes = []
    for x, y, w, h in boxes:
        points = np.array([[x, y], [x+w, y], [x+w, y+h], [x, y+h]])
        transformed = (points - center) @ forward.T + center
        start, end = transformed.min(axis=0), transformed.max(axis=0)
        result_boxes.append([*start.tolist(), *(end-start).tolist()])
    buffer = io.BytesIO()
    updated.save(buffer, format="JPEG", quality=95, subsampling=0)
    return buffer.getvalue(), result_boxes, {
        "rotation_deg": angle, "saturation_factor": saturation, "fit_scale": scale,
    }


def low_light(member):
    note = (member["lighting_note"] or "").lower()
    return member["lighting_inventory_category"] in DARK or (
        member["kind"] != "positive" and note.startswith(("night_clock", "night_consistent", "night/flash"))
    )


def augment(image, boxes, member):
    rng = random.Random(f'{SEED}:{member["source_id"]}')
    is_dark = low_light(member)
    angle = rng.uniform(2, 5) if is_dark else rng.uniform(3, 12)
    angle = round(angle * rng.choice([-1, 1]), 4)
    saturation = 1.0
    if not is_dark and member["kind"] == "positive":
        saturation = round(rng.uniform(0.92, 1.08), 4)
    # Fit the entire tilted frame in the square so edge boxes cannot be clipped.
    rad = math.radians(angle)
    cos, sin = math.cos(rad), math.sin(rad)
    scale = 1 / (abs(cos) + abs(sin))
    cx = cy = SIZE / 2
    a, b = cos / scale, -sin / scale
    d, e = sin / scale, cos / scale
    variant = image.transform(
        (SIZE, SIZE), Image.Transform.AFFINE,
        (a, b, cx - a * cx - b * cy, d, e, cy - d * cx - e * cy),
        resample=Image.Resampling.BICUBIC, fillcolor=(0, 0, 0),
    )
    if saturation != 1:
        variant = ImageEnhance.Color(variant).enhance(saturation)

    updated_boxes = []
    for x, y, width, height in boxes:
        points = [
            (cx + scale * (cos * (px - cx) + sin * (py - cy)),
             cy + scale * (-sin * (px - cx) + cos * (py - cy)))
            for px, py in ((x, y), (x + width, y), (x, y + height), (x + width, y + height))
        ]
        xs, ys = zip(*points)
        x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
        assert min(x1, y1) >= -1e-7 and max(x2, y2) <= SIZE + 1e-7
        x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, SIZE), min(y2, SIZE)
        assert x1 < x2 and y1 < y2
        updated_boxes.append([x1, y1, x2 - x1, y2 - y1])
    return variant, updated_boxes, {"rotation_deg": angle, "fit_scale": round(scale, 6), "saturation_factor": saturation}



def replay(n, output=None):
    folder=ROOT/'datasets'/('phase2_'+n)
    members=json.loads((folder/'membership.json').read_text())
    src={r['source_id']:r for r in members if r['split']=='train' and not r['augmented']}
    if n=='400':
        records=json.loads((ROOT/'galleries/400/originals/photos.js').read_text().split('=',1)[1].rstrip(';'))
        start={r['id']:r['boxes'] for r in records}
    count=diff=0
    for r in members:
        if not r['augmented']:continue
        key=r['source_id']
        if n=='399':
            original=src[key]
            with Image.open(folder/'train'/original['file_name']) as image:
                raw,boxes,t=gentle(image.convert('RGB'),original['offline_boxes'],original,r['variant'])
        else:
            with Image.open(folder/'originals'/r['file_name']) as image:
                photo,boxes,t=augment(image.convert('RGB'),start[key],r)
            buf=io.BytesIO()
            photo.save(buf,'JPEG',quality=95,subsampling=0)
            raw=buf.getvalue()
        assert np.allclose(boxes,r['offline_boxes'],atol=.002),key
        diff+=raw!=(folder/'train'/r['file_name']).read_bytes()
        count+=1
        if output:
            (output/r['file_name']).write_bytes(raw)
    print(n,count,'variants, matching boxes. Different JPEG encodings:',diff)
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset',choices=['399','400'])
    parser.add_argument('--output',type=Path,help='New directory for regenerated variants')
    a=parser.parse_args()
    if a.output:a.output.mkdir(parents=True,exist_ok=False)
    replay(a.dataset,a.output)

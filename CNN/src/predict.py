"""Predict fire/smoke boxes using the validated registry model by default."""
import argparse
import json
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from torchvision.transforms.functional import pil_to_tensor

from common import load_detector, save_json, select_device
from calibration import load_thresholds, checkpoint_sha256
from data import ROOT
from detector import CLASS_NAMES


def resolve_checkpoint(requested=None, registry=None):
    if requested is not None:
        return Path(requested).resolve(), {'selection_source':'explicit_checkpoint'}
    registry = Path(registry) if registry is not None else ROOT/'reports/BEST_MODEL.json'
    if not registry.is_file():
        raise FileNotFoundError('No validated model registry. Supply --checkpoint explicitly.')
    selected = json.loads(registry.read_text(encoding='utf-8-sig'))
    if selected.get('selection_split') != 'val' or selected.get('test_pending',True):
        raise ValueError('Registry model is not fully reported yet. Supply --checkpoint explicitly to inspect another model.')
    path = Path(selected['checkpoint'])
    path = path.resolve() if path.is_absolute() else (ROOT/path).resolve()
    if not path.is_relative_to((ROOT/'outputs').resolve()):
        raise ValueError('Registered checkpoint must be inside project outputs')
    checksum = checkpoint_sha256(path)
    if checksum != selected.get('checkpoint_sha256'):
        raise ValueError('Registered checkpoint checksum changed; inspect the model registry.')
    return path, {'selection_source':'validation_registry','run_id':selected['run_id'],
                  'registry_checkpoint_sha256':checksum}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image',type=Path,required=True)
    parser.add_argument('--checkpoint',type=Path,help='Override the model in reports/BEST_MODEL.json')
    parser.add_argument('--output',type=Path,default=ROOT/'outputs/prediction.jpg')
    parser.add_argument('--score-threshold',type=float,help='Override both class thresholds')
    parser.add_argument('--calibration',type=Path,help='Explicit validation-calibrated thresholds; may trade precision for recall')
    parser.add_argument('--device',default='auto')
    args = parser.parse_args()
    if args.score_threshold is not None and not 0 <= args.score_threshold <= 1:
        raise ValueError('Score threshold must be in [0, 1]')
    if args.score_threshold is not None and args.calibration is not None:
        raise ValueError('Choose either --score-threshold or --calibration')
    if args.output.suffix.lower() not in ('.jpg','.jpeg','.png','.webp'):
        raise ValueError('Choose a .jpg, .jpeg, .png or .webp output image')
    if args.output.resolve() == args.image.resolve():
        raise ValueError('Output must differ from the source image')
    checkpoint_path, provenance = resolve_checkpoint(args.checkpoint)
    checksum = checkpoint_sha256(checkpoint_path)
    device = select_device(args.device)
    model, checkpoint = load_detector(checkpoint_path,device)
    if checkpoint_sha256(checkpoint_path) != checksum:
        raise ValueError('Checkpoint changed while loading; use a stable checkpoint')
    if provenance.get('registry_checkpoint_sha256',checksum) != checksum:
        raise ValueError('Registry checkpoint changed before loading')
    model.eval()
    if args.score_threshold is not None:
        thresholds = {1:args.score_threshold,2:args.score_threshold}
    elif args.calibration is not None:
        thresholds = load_thresholds(args.calibration,checkpoint_path)
    else:
        thresholds = {1:0.5,2:0.5}
    with Image.open(args.image) as source:
        image = source.convert('RGB')
    with torch.inference_mode():
        prediction = model([pil_to_tensor(image).float().div(255).to(device)])[0]
    draw = ImageDraw.Draw(image)
    records = []
    for box, score, label in zip(prediction['boxes'].cpu().tolist(),
                                 prediction['scores'].cpu().tolist(),
                                 prediction['labels'].cpu().tolist()):
        if score < thresholds[label]:
            continue
        name = CLASS_NAMES[label]
        draw.rectangle(box,outline='red' if name=='fire' else 'blue',width=3)
        draw.text((max(0,box[0]),max(0,box[1]-14)),f'{name} {score:.2f}',
                  fill='red' if name=='fire' else 'blue',stroke_width=1,stroke_fill='white')
        records.append({'class_id_yolo':label-1,'name':name,'score':score,'box_xyxy':box})
    args.output.parent.mkdir(parents=True,exist_ok=True)
    image.save(args.output)
    save_json(args.output.with_suffix('.json'),{
        'image':str(args.image.resolve()),'checkpoint':str(checkpoint_path),
        'checkpoint_sha256':checksum,'checkpoint_epoch':checkpoint['epoch'],
        'model_selection':provenance,'checkpoint_smoke_test':checkpoint['config']['smoke_test'],
        'score_thresholds':{CLASS_NAMES[label]:value for label,value in thresholds.items()},
        'calibration':str(args.calibration.resolve()) if args.calibration else None,
        'box_format':'xyxy pixels','detections':records})
    print(f'Checkpoint: {checkpoint_path} | SHA-256: {checksum}',flush=True)
    print(f'Saved {args.output} | detections={len(records)}',flush=True)
    if checkpoint['config']['smoke_test']:
        print('Smoke-test checkpoint: predictions are not trained results.',flush=True)


if __name__=='__main__':
    main()

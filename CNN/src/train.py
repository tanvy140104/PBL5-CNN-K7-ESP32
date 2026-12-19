"""Train CNN K7 + Faster R-CNN on HomeFire's supplied train/validation splits."""
import argparse
import csv
import json
import random
import time
from pathlib import Path

import torch
import torchvision
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler

from common import atomic_save, save_json, select_device, validate_config
from data import ROOT, HomeFireDataset, collate_fn
from detector import build_detector
from metrics import evaluate_model
from training_losses import detection_loss


def smoke_subset(dataset):
    # Exercise both object classes and a background-only image.
    indices = []
    for expected in ({0}, {1}, set()):
        indices.append(next(i for i, rows in enumerate(dataset.annotations)
                            if {row[0] for row in rows} == expected))
    return Subset(dataset, indices)


def make_loader(dataset, config, train=False, generator=None):
    sampler = None
    multiplier = config.get('smoke_sampling_multiplier', 1.0)
    background_multiplier = config.get('background_sampling_multiplier', 1.0)
    if train and (multiplier != 1.0 or background_multiplier != 1.0):
        annotations = ([dataset.dataset.annotations[i] for i in dataset.indices]
                       if isinstance(dataset, Subset) else dataset.annotations)
        weights = [background_multiplier if not rows else multiplier if any(row[0] == 1 for row in rows) else 1.0 for rows in annotations]
        sampler = WeightedRandomSampler(weights, len(weights), replacement=True, generator=generator)
    return DataLoader(dataset, batch_size=config['batch_size'], shuffle=train and sampler is None,
                      sampler=sampler, num_workers=config['workers'], collate_fn=collate_fn,
                      pin_memory=torch.cuda.is_available(), generator=generator)


def train_epoch(model, loader, optimizer, device, accumulation_steps=1, freeze_bn_stats=False, box_reg_loss_weight=1.0):
    model.train()
    if freeze_bn_stats:
        for module in model.modules():
            if isinstance(module, torch.nn.BatchNorm2d):
                module.eval()
    totals, count = {}, 0
    optimizer.zero_grad(set_to_none=True)
    for step, (images, targets) in enumerate(loader, 1):
        images = [image.to(device) for image in images]
        targets = [{key: value.to(device) for key, value in target.items()} for target in targets]
        losses = model(images, targets)
        loss, raw_loss = detection_loss(losses, box_reg_loss_weight)
        if not torch.isfinite(loss):
            raise RuntimeError(f'Non-finite loss: {losses}')
        window_start = ((step - 1) // accumulation_steps) * accumulation_steps
        divisor = min(accumulation_steps, len(loader) - window_start)
        (loss / divisor).backward()
        if step % accumulation_steps == 0 or step == len(loader):
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0, error_if_nonfinite=True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        batch_size = len(images)
        count += batch_size
        for name, value in {'loss': loss, 'raw_loss': raw_loss, **losses}.items():
            totals[name] = totals.get(name, 0.0) + float(value.detach()) * batch_size
        if step % 25 == 0 or step == len(loader):
            print(f'Train {step}/{len(loader)} batches | loss={totals["loss"] / count:.4f}', flush=True)
    return {key: value / count for key, value in totals.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/homefire_k7.json')
    parser.add_argument('--output', type=Path)
    initialization = parser.add_mutually_exclusive_group()
    initialization.add_argument('--resume', type=Path)
    initialization.add_argument('--init-checkpoint', type=Path, help='Warm-start weights in a NEW run; reset optimizer and scheduler')
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--workers', type=int)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--smoke-test', action='store_true')
    parser.add_argument('--experiment-id', help='Record every completed epoch in reports/experiment_events.jsonl')
    args = parser.parse_args()
    checkpoint = None
    if args.resume:
        checkpoint = torch.load(args.resume, map_location='cpu', weights_only=True)
        config = checkpoint['config'].copy()
        output = args.output or args.resume.resolve().parent
    else:
        config = json.loads(args.config.read_text(encoding='utf-8-sig'))
        config['smoke_test'] = args.smoke_test
        if args.smoke_test:
            config['epochs'] = 1
        output = args.output or ROOT / 'outputs' / ('smoke_test' if args.smoke_test else 'homefire_k7')
    for key in ('epochs', 'batch_size', 'workers'):
        value = getattr(args, key)
        if value is not None:
            config[key] = value
    validate_config(config)
    output = output.resolve()
    if checkpoint and output != args.resume.resolve().parent:
        raise ValueError('Resume in the original checkpoint directory; omit --output')
    if not checkpoint and output.exists() and any(output.iterdir()):
        raise ValueError(f'Output directory is not empty: {output}. Choose --output or use --resume.')
    output.mkdir(parents=True, exist_ok=True)
    random.seed(config['seed'])
    torch.manual_seed(config['seed'])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config['seed'])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = select_device(args.device)
    print(f'Device: {device} | mode: {"SMOKE TEST" if config["smoke_test"] else "FULL TRAINING"}', flush=True)
    train_data = HomeFireDataset('train', augment=True,
                                 flip_probability=config['horizontal_flip_probability'])
    val_data = HomeFireDataset('val')
    signatures = {'train': train_data.signature, 'val': val_data.signature}
    if checkpoint and signatures != checkpoint['dataset_signatures']:
        raise ValueError('Dataset splits or labels changed since checkpoint was saved')
    if config['smoke_test']:
        train_data, val_data = smoke_subset(train_data), smoke_subset(val_data)
    generator = torch.Generator()
    train_loader = make_loader(train_data, config, train=True, generator=generator)
    val_loader = make_loader(val_data, config)
    model = build_detector(config).to(device)
    initialization_source = None
    if args.init_checkpoint:
        initial = torch.load(args.init_checkpoint, map_location='cpu', weights_only=True)
        if initial['config']['architecture'] != config['architecture'] or initial['dataset_signatures'] != signatures:
            raise ValueError('Warm-start architecture or train/validation data does not match')
        model.load_state_dict(initial['model_state_dict'])
        initialization_source = {'checkpoint': str(args.init_checkpoint.resolve()), 'epoch': initial['epoch']}
        print(f'Warm-start: {args.init_checkpoint}, source epoch {initial["epoch"]}; new optimizer', flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'],
                                 weight_decay=config['weight_decay'])
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=config['scheduler_step'],
                                               gamma=config['scheduler_gamma'])
    history, best, bad_epochs, start = [], -1.0, 0, 1
    if checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        history, best = checkpoint['history'], checkpoint['best_val_map_50_95']
        bad_epochs, start = checkpoint['bad_epochs'], checkpoint['epoch'] + 1
        random.setstate(checkpoint['random_state'])
        torch.set_rng_state(checkpoint['torch_rng_state'])
        if torch.cuda.is_available() and checkpoint['cuda_rng_states']:
            torch.cuda.set_rng_state_all(checkpoint['cuda_rng_states'])
    if start > config['epochs']:
        raise ValueError(f'Checkpoint already reached epoch {start - 1}; increase --epochs')
    environment = {'torch': str(torch.__version__), 'torchvision': str(torchvision.__version__),
                   'device': str(device),
                   'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None}
    save_json(output / 'run.json', {'config': config, 'environment': environment,
              'dataset_signatures': signatures, 'train_images': len(train_data), 'val_images': len(val_data),
              'initialized_from': initialization_source or (checkpoint.get('initialized_from') if checkpoint else None),
              'forked_from': checkpoint.get('forked_from') if checkpoint else None,
              'optimizer_lr_at_start': optimizer.param_groups[0]['lr']})
    def checkpoint_state(epoch):
        return {'epoch': epoch, 'config': config, 'model_state_dict': model.state_dict(),
                 'optimizer_state_dict': optimizer.state_dict(), 'scheduler_state_dict': scheduler.state_dict(),
                 'history': history, 'best_val_map_50_95': best, 'bad_epochs': bad_epochs,
                 'dataset_signatures': signatures, 'environment': environment,
                 'initialized_from': initialization_source or (checkpoint.get('initialized_from') if checkpoint else None),
                 'forked_from': checkpoint.get('forked_from') if checkpoint else None,
                 'random_state': random.getstate(), 'torch_rng_state': torch.get_rng_state(),
                 'cuda_rng_states': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}

    if args.init_checkpoint and config.get('evaluate_initialization', False):
        print('Evaluating warm-start weights at the new resolution before training...', flush=True)
        initial_metrics, _ = evaluate_model(model, val_loader, device)
        best = initial_metrics['map_50_95']
        if best is None:
            raise ValueError('No objects in initial validation evaluation')
        save_json(output / 'initial_metrics.json', initial_metrics)
        initial_state = checkpoint_state(0)
        atomic_save(initial_state, output / 'best.pt')
        atomic_save(initial_state, output / 'last.pt')
        print(f'Initial validation mAP50-95={best:.4f}; saved rollback checkpoint at epoch 0', flush=True)

    if args.experiment_id:
        from experiment_log import emit, compact, snapshot
        code_snapshot = snapshot(args.experiment_id, config)
        emit(args.experiment_id, 'training_started', config=config, environment=environment,
             dataset_signatures=signatures, snapshot=code_snapshot,
             source_checkpoint=str((checkpoint.get('forked_from') or {}).get('checkpoint') or args.init_checkpoint or args.resume or 'random initialization') if checkpoint else str(args.init_checkpoint or 'random initialization'),
             active_checkpoint=str(args.init_checkpoint or args.resume or 'random initialization'),
             note=f'Bat dau tu epoch {start}; config va source snapshot da duoc luu.',
             command=__import__('sys').argv)
    for epoch in range(start, config['epochs'] + 1):
        generator.manual_seed(config['seed'] + epoch)
        print(f'\nEpoch {epoch}/{config["epochs"]}', flush=True)
        began = time.perf_counter()
        learning_rate = optimizer.param_groups[0]['lr']
        losses = train_epoch(model, train_loader, optimizer, device,
                             config.get('gradient_accumulation_steps', 1),
                             config.get('freeze_bn_stats', False),
                             config.get('box_reg_loss_weight', 1.0))
        metrics, _ = evaluate_model(model, val_loader, device)
        score = metrics['map_50_95']
        if score is None:
            raise ValueError('Validation contains no ground truth objects')
        improved = score > best
        best, bad_epochs = (score, 0) if improved else (best, bad_epochs + 1)
        history.append({'epoch': epoch, 'train_loss': losses['loss'], 'val_map_50': metrics['map_50'],
                        'val_map_50_95': score, 'learning_rate': learning_rate,
                        'val_precision': metrics['operating_point']['macro_precision'],
                        'val_recall': metrics['operating_point']['macro_recall'],
                        'val_f1': metrics['operating_point']['macro_f1'],
                        'val_image_presence_accuracy': metrics['image_presence_accuracy'],
                        'elapsed_seconds': time.perf_counter() - began,
                        **{name: value for name, value in losses.items() if name != 'loss'}})
        scheduler.step()
        state = checkpoint_state(epoch)
        atomic_save(state, output / 'last.pt')
        if improved:
            atomic_save(state, output / 'best.pt')
        with (output / 'history.csv').open('w', encoding='utf-8', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(key for row in history for key in row)))
            writer.writeheader()
            writer.writerows(history)
        save_json(output / 'validation_metrics.json', {**metrics, 'epoch': epoch,
                  'smoke_test': config['smoke_test']})
        if args.experiment_id:
            emit(args.experiment_id, 'epoch_completed', epoch=epoch, validation=compact(metrics),
                 train_loss=losses['loss'], learning_rate=learning_rate,
                 note=f'Epoch {epoch}: val mAP50-95={score:.6f}, best={best:.6f}; checkpoint da luu.',
                 artifacts=[str((output/'history.csv').relative_to(ROOT)) if output.is_relative_to(ROOT) else str(output/'history.csv'),
                            str((output/'validation_metrics.json').relative_to(ROOT)) if output.is_relative_to(ROOT) else str(output/'validation_metrics.json')])
        print(f'loss={losses["loss"]:.4f} | val mAP50={metrics["map_50"]:.4f} | '
              f'val mAP50-95={score:.4f} | best={best:.4f} | '
              f'P={metrics["operating_point"]["macro_precision"]:.4f} | '
              f'R={metrics["operating_point"]["macro_recall"]:.4f} | '
              f'F1={metrics["operating_point"]["macro_f1"]:.4f} | '
              f'image accuracy={metrics["image_presence_accuracy"]:.4f}', flush=True)
        if bad_epochs >= config['patience']:
            print('Early stopping: validation mAP did not improve.', flush=True)
            break
    if args.experiment_id:
        emit(args.experiment_id, 'training_completed', best_validation_map_50_95=best,
             note=f'Hoan tat train; checkpoint tot nhat theo validation mAP50-95={best:.6f}.')
    print(f'Completed. Best checkpoint: {output / "best.pt"}', flush=True)
    if config['smoke_test']:
        print('SMOKE TEST ONLY: these metrics do not measure model quality.', flush=True)


if __name__ == '__main__':
    main()

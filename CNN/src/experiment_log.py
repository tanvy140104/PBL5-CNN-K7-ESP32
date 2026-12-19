"""Append-only experiment events and a Vietnamese report generated from measured artifacts."""
import argparse
import hashlib
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / 'reports'
EVENTS = REPORTS / 'experiment_events.jsonl'
JOURNAL = REPORTS / 'NHAT_KY_THI_NGHIEM.md'


def now():
    return datetime.now(timezone.utc).astimezone(timezone(timedelta(hours=7))).isoformat(timespec='seconds')


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def snapshot(run_id, config):
    target = REPORTS / 'snapshots' / run_id
    if not target.resolve().is_relative_to(REPORTS.resolve()):
        raise ValueError('Snapshot outside reports directory')
    target.mkdir(parents=True, exist_ok=True)
    checksums = {}
    for source in [*sorted((ROOT/'src').glob('*.py')), ROOT/'requirements.txt', *sorted((ROOT/'manifests').glob('*.csv'))]:
        relative = source.relative_to(ROOT)
        destination = target / relative
        if destination.exists():
            continue  # Historical snapshots are immutable.
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(source.read_bytes())
        checksums[relative.as_posix()] = digest(source)
    if not (target/'config.json').exists():
        atomic_json(target/'config.json', config)
    existing = read_json(target/'sha256.json') if (target/'sha256.json').exists() else {}
    atomic_json(target/'sha256.json', {**existing, **checksums})
    return str(target.relative_to(ROOT)).replace('\\', '/')


def verify_snapshot(run_id):
    target = REPORTS / 'snapshots' / run_id
    expected = read_json(target/'sha256.json')
    changed = [name for name, checksum in expected.items()
               if not (ROOT/name).is_file() or digest(ROOT/name) != checksum]
    if changed:
        raise ValueError(f'Source/data index changed since the snapshot: {changed}')
    return True


def emit(run_id, kind, **details):
    REPORTS.mkdir(exist_ok=True)
    event = {'recorded_at': now(), 'timezone': 'Asia/Bangkok', 'run_id': run_id, 'event': kind, **details}
    previous = EVENTS.read_text(encoding='utf-8') if EVENTS.exists() else ''
    if previous and not previous.endswith('\n'):
        previous += '\n'
    temporary = EVENTS.with_name(EVENTS.name + '.tmp')
    with temporary.open('w', encoding='utf-8', newline='\n') as handle:
        handle.write(previous + json.dumps(event, ensure_ascii=False, allow_nan=False) + '\n')
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(EVENTS)
    render()
    return event


def load_events():
    if not EVENTS.exists():
        return []
    return [json.loads(line) for line in EVENTS.read_text(encoding='utf-8').splitlines() if line.strip()]


def experiments():
    result = {}
    for event in load_events():
        entry = result.setdefault(event['run_id'], {'run_id': event['run_id'], 'events': []})
        entry['events'].append(event)
        for key, value in event.items():
            if key not in ('event', 'recorded_at', 'timezone', 'run_id'):
                entry[key] = value
        entry['last_event'] = event['event']
    return result


def compact(metrics):
    point = metrics.get('operating_point', {})
    return {key: metrics.get(key) for key in ('map_50', 'map_50_95', 'image_presence_accuracy', 'images', 'checkpoint_epoch', 'checkpoint_sha256', 'dataset_signature', 'split', 'partial_evaluation', 'image_presence_balanced_accuracy')} | {
        'macro_precision': point.get('macro_precision'), 'macro_recall': point.get('macro_recall'), 'macro_f1': point.get('macro_f1'),
        'per_class': metrics.get('per_class', {}), 'operating_point': point}


def render():
    entries = experiments()
    fmt = lambda value: '-' if value is None else f'{100*value:.2f}%'
    lines = ['# Nhật ký thí nghiệm CNN K7 / HomeFire', '',
             f'Cập nhật: {now()} (Asia/Bangkok). Dữ liệu gốc: reports/experiment_events.jsonl; tài liệu này được dựng lại từ các sự kiện, không ghi đè các phép đo cũ.', '',
             '## Quy tắc đánh giá', '',
             '- Giữ nguyên train/validation/test = 3.900/1.300/1.300 ảnh. CNN K7 vẫn là backbone; chưa đổi sang model khác.',
             '- Chọn cấu hình và checkpoint bằng validation mAP50-95. Dùng Precision/Recall/F1 tại confidence 0,5, IoU 0,5 để phân tích điểm vận hành.',
             '- Accuracy theo ảnh yêu cầu đúng cả trạng thái có/không có lửa và khói, không đánh giá vị trí hộp. Không thay thế mAP bằng accuracy.',
             '- Test đã được xem ở các lần báo cáo trước. Các thử nghiệm mới không dùng test để chọn tham số; chỉ báo cáo test sau khi chốt ứng viên bằng validation. Đây không phải một test hoàn toàn chưa từng được quan sát.',
             '- Đổi confidence không làm AP/mAP tăng. Phân biệt hiệu chỉnh ngưỡng, thay đổi cấu hình suy luận và cập nhật trọng số.',
             '- V2 đổi nhiều yếu tố đồng thời; không thể quy toàn bộ mức tăng cho riêng BatchNorm hoặc riêng lấy mẫu khói nếu chưa có ablation.',
             '- Những mục lịch sử được khôi phục từ artifact được ghi rõ retrospective; không giả lập log thời gian thực đã không tồn tại.', '',
             '## Bảng tổng hợp', '',
             '| ID | Thí nghiệm | Trạng thái / quyết định | Val mAP50 | Val mAP50-95 | Test mAP50-95 |',
             '| --- | --- | --- | ---: | ---: | ---: |']
    for run_id, entry in entries.items():
        val = entry.get('validation', {})
        test = entry.get('test', {})
        decision = entry.get('decision', entry['last_event'])
        lines.append(f'| {run_id} | {entry.get("title", run_id)} | {decision} | {fmt(val.get("map_50"))} | {fmt(val.get("map_50_95"))} | {fmt(test.get("map_50_95"))} |')
    for run_id, entry in entries.items():
        lines += ['', f'## {run_id} — {entry.get("title", run_id)}', '',
                  f'**Lý do / giả thuyết:** {entry.get("reason", "Chưa ghi nhận")}', '',
                  f'**Thay đổi:** {entry.get("changes", "Xem cấu hình")}', '',
                  f'**Nguồn checkpoint:** `{entry.get("source_checkpoint", "khởi tạo mới / không áp dụng")}`', '',
                  f'**Quyết định:** {entry.get("decision", entry["last_event"])}', '']
        if entry.get('retrospective'):
            lines += ['Mục này được khôi phục từ các file kết quả đã có, không phải ghi chú được tạo tại thời điểm thí nghiệm bắt đầu.', '']
        if entry.get('config'):
            lines += ['Cấu hình thực tế:', '', '```json', json.dumps(entry['config'], ensure_ascii=False, indent=2), '```', '']
        if entry.get('validation') or entry.get('test'):
            lines += ['| Tập | mAP50 | mAP50-95 | Accuracy theo ảnh | Precision macro | Recall macro | F1 macro |',
                      '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
            for label, key in (('Validation','validation'), ('Test','test')):
                m = entry.get(key)
                if m:
                    lines.append('| '+label+' | '+' | '.join(fmt(m.get(k)) for k in ('map_50','map_50_95','image_presence_accuracy','macro_precision','macro_recall','macro_f1'))+' |')
            lines += ['']
        for label, key in (('Validation','validation'), ('Test','test')):
            measurement = entry.get(key, {})
            per_class = measurement.get('per_class', {})
            if per_class:
                lines += [f'Per-class {label} (confidence 0,5 / IoU 0,5):', '',
                          '| Class | GT boxes | AP50 | AP50-95 | Precision | Recall | F1 |',
                          '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
                for name, scores in per_class.items():
                    op = measurement.get('operating_point', {}).get('per_class', {}).get(name, {})
                    values = [scores.get('map_50'), scores.get('map_50_95'), op.get('precision'), op.get('recall'), op.get('f1')]
                    lines.append(f'| {name} | {scores.get("ground_truth_boxes", "-")} | '+' | '.join(fmt(value) for value in values)+' |')
                lines += ['']
        lines += ['Diễn biến theo từng bước:', '']
        for event in entry['events']:
            note = event.get('note', event.get('decision', event.get('reason', '')))
            lines.append(f'- {event["recorded_at"]} — **{event["event"]}**: {note}')
            if event.get('command'):
                lines += ['', '```text', json.dumps(event['command'], ensure_ascii=False), '```', '']
        artifacts = list(entry.get('artifacts', []))
        if entry.get('snapshot'):
            artifacts.append(entry['snapshot'])
        if artifacts:
            lines += ['', 'Artifact / bằng chứng:', '']
            for artifact in artifacts:
                path = Path(artifact)
                relative = path.relative_to(ROOT) if path.is_absolute() and path.is_relative_to(ROOT) else path
                lines.append(f'- [{relative.as_posix()}](../{relative.as_posix()})')
    lines += ['', '## Giới hạn khi diễn giải', '',
              'Các phép đo dùng một bộ chia cố định và số lần chạy hữu hạn trên GTX 1650 4 GB. Phiên bản tốt nhất là tốt nhất theo tiêu chí validation trong các phương án đã thử; chưa chứng minh tối ưu tuyệt đối hoặc độ ổn định qua nhiều seed. Chỉ kết luận nguyên nhân khi phép thử cô lập đúng yếu tố thay đổi.', '']
    REPORTS.mkdir(exist_ok=True)
    temporary = JOURNAL.with_suffix('.tmp')
    temporary.write_text('\n'.join(lines), encoding='utf-8')
    temporary.replace(JOURNAL)


def bootstrap():
    known = experiments()
    historical = [
        ('HF-001', 'Baseline CNN K7 + Faster R-CNN', 'homefire_k7', 'configs/homefire_k7.json',
         'Thiết lập mốc so sánh từ đầu với dữ liệu HomeFire.', 'Train từ đầu, kernel đầu 7x7, ảnh 384/640, batch size 1; chọn epoch 23 bằng validation.', 'Mốc baseline.'),
        ('HF-002', 'V1: tăng độ phân giải và lấy mẫu khói', 'homefire_k7_tuned', 'configs/homefire_k7_tuned.json',
         'Thử tăng chi tiết ảnh và ưu tiên khói do bỏ sót khói cao.', 'Ảnh 512/768, smoke sampler 2, accumulation 2; warm-start baseline.', 'Loại / dừng: validation giảm sau epoch đầu.'),
        ('HF-003', 'V2: ổn định BatchNorm và tăng proposal', 'homefire_k7_tuned_v2', 'configs/homefire_k7_tuned_v2.json',
         'Giảm dao động thống kê BatchNorm ở batch size 1, giữ ảnh gốc và thử tăng độ bao phủ proposal.', 'Ảnh 384/640, freeze BN stats, smoke sampler 1,5, proposal test 2000/1000, fine-tune 6 epoch.', 'Giữ: validation và test đều tăng so với baseline; còn báo nhầm khói.'),
    ]
    for run_id, title, name, config_path, reason, changes, decision in historical:
        if run_id in known:
            continue
        folder = ROOT/'outputs'/name
        config = read_json(ROOT/config_path)
        val_path = next((p for p in [folder/'val_metrics_full.json', folder/'validation_metrics.json'] if p.exists()), None)
        test_path = next((p for p in [folder/'test_metrics_full.json', folder/'test_metrics.json'] if p.exists()), None)
        emit(run_id, 'historical_import', title=title, reason=reason, changes=changes, config=config,
             retrospective=True, decision=decision, validation=compact(read_json(val_path)) if val_path else {},
             test=compact(read_json(test_path)) if test_path else {},
             source_checkpoint='khởi tạo mới' if name=='homefire_k7' else 'outputs/homefire_k7/best.pt',
             note='Khôi phục từ JSON metrics, history.csv và config có sẵn; các số được giữ nguyên.',
             artifacts=[str(p.relative_to(ROOT)) for p in [ROOT/config_path, folder/'history.csv', val_path, test_path] if p is not None and p.exists()])
    render()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bootstrap', action='store_true')
    args = parser.parse_args()
    bootstrap() if args.bootstrap else render()
    print(JOURNAL)

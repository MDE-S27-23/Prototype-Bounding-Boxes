"""Process every JPG/PNG in one folder, with independent result folders.

Usage: python batch_run.py ["Tray Imaging Project"] --output-dir "batch_results"
"""
import argparse
import json
import csv
import statistics
from pathlib import Path
import subprocess
import sys


def main():
    p = argparse.ArgumentParser(description='Batch analyze tray photographs')
    p.add_argument('folder', nargs='?',
                   default=str(Path(__file__).resolve().parent / 'Tray Imaging Project'),
                   help='Folder containing JPG/PNG images (default: Tray Imaging Project next to this script)')
    p.add_argument('--output-dir', default='batch_results')
    p.add_argument('--cell-pitch-in', type=float, default=None)
    p.add_argument('--max-dimension', type=int, default=2200)
    args = p.parse_args()
    folder = Path(args.folder)
    if not folder.is_dir():
        p.error(f'Not a directory: {folder}')
    files = sorted(f for f in folder.iterdir() if f.suffix.lower() in ('.jpg','.jpeg','.png'))
    if not files:
        p.error(f'No JPG/PNG files found in {folder}')
    failures = []
    for i, f in enumerate(files, 1):
        print(f'\n[{i}/{len(files)}] {f.name}',flush=True)
        cmd = [sys.executable, str(Path(__file__).with_name('main.py')),
               str(f), '--output-dir', str(Path(args.output_dir)/f.stem),
               '--max-dimension',str(args.max_dimension)]
        if args.cell_pitch_in is not None:
            cmd += ['--cell-pitch-in',str(args.cell_pitch_in)]
        if subprocess.run(cmd).returncode != 0:
            failures.append(f.name)
    # Machine-readable batch overview for finding photos with anomalous masks
    summary=[]
    for f in files:
        report_path=Path(args.output_dir)/f.stem/'quality_report.json'
        if not report_path.exists():continue
        try:
            report=json.loads(report_path.read_text(encoding='utf-8'))
            summary.append({'file':f.name,'rows':report['grid']['rows'],
                'columns':report['grid']['columns'],
                'seedling_cells':report['cells']['seedlings'],
                'review_cells':report['cells']['review'],
                'review_pct':round(100*report['cells']['review']/max(1,report['cells']['total']),1),
                'coverage':report['segmentation']['image_mask_coverage'],
                'area_mm2':report['segmentation']['total_foliage_mm2'],
                'unassigned_pixels':report['segmentation']['unassigned_pixels']})
        except (ValueError,KeyError):
            failures.append(f.name+' (unreadable QA report)')
    if summary:
        med=statistics.median(s['coverage'] for s in summary)
        for row in summary:
            ratio=row['coverage']/med if med else 0
            row['coverage_warning']='REVIEW' if ratio<.48 or ratio>1.9 else ''
            row['grid_warning']='REVIEW' if row['columns']!=statistics.mode(r['columns'] for r in summary) else ''
            row['quality_warning']='REVIEW' if row['review_pct']>25 else ''
        outdir=Path(args.output_dir);outdir.mkdir(parents=True,exist_ok=True)
        with (outdir/'batch_summary.csv').open('w',newline='',encoding='utf-8-sig') as f:
            writer=csv.DictWriter(f,fieldnames=list(summary[0]))
            writer.writeheader();writer.writerows(summary)
        print('Saved batch_summary.csv. Coverage differences are warnings, not proven errors.')
    print(f'\nFinished: {len(files)-len(failures)}/{len(files)} photos analyzed.')
    if failures:
        print('Needs review / perspective selection: ' + ', '.join(failures))
        raise SystemExit(1)


if __name__ == '__main__':
    main()

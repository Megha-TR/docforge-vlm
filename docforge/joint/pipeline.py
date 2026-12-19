"""Execute a fresh pilot without browser polling; stop and back up on failure."""
import json
import os
import signal
import shutil
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from docforge.extraction.data import sha256
from docforge.extraction.experiment import environment, save_json
from docforge.joint.experiment import validate
from docforge.utils.io import load_yaml, read_jsonl

STAGES = ('prepare', 'check', 'preflight', 'overfit', 'baseline', 'train-joint',
          'eval-joint', 'train-extraction', 'eval-extraction', 'report', 'demo')


def stage_command(stage, cfg, config_path):
    if stage == 'demo':
        first = read_jsonl(Path(cfg['run_dir']) / 'data/test_clean.jsonl')[0]
        return [sys.executable, '-u', 'scripts/predict.py', '--task', 'joint',
                '--checkpoint', str(Path(cfg['run_dir']) / 'adapter_joint/best'),
                '--image', first['image'], '--max-new-tokens', str(cfg['max_new_tokens']),
                '--output', str(Path(cfg['run_dir']) / 'demo_prediction.json')]
    return [sys.executable, '-u', 'scripts/joint_experiment.py', stage, '--config', str(config_path)]


def execute(command, log_path):
    with log_path.open('w') as log:
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, bufsize=1, start_new_session=True) as process:
            try:
                for line in process.stdout:
                    print(line, end='', flush=True)
                    log.write(line)
                    log.flush()
                code = process.wait()
            except BaseException:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                    process.wait(timeout=10)
                except ProcessLookupError:
                    pass
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=10)
                raise
    if code:
        raise subprocess.CalledProcessError(code, command)


def backup_run(run, destination_dir, run_id):
    run, destination_dir = Path(run), Path(destination_dir)
    if destination_dir.resolve().is_relative_to(run.resolve()):
        raise ValueError('Backup directory must be outside the run directory')
    destination_dir.mkdir(parents=True, exist_ok=True)
    name = f'{run.name}-{run_id}.zip'
    destination = destination_dir / name
    partial = destination.with_suffix('.zip.partial')
    with tempfile.TemporaryDirectory(prefix='docforge-backup-') as temporary:
        local = Path(temporary) / name
        with ZipFile(local, 'w', compression=ZIP_DEFLATED) as archive:
            for path in sorted(run.rglob('*')):
                if path.is_file():
                    archive.write(path, str(Path('outputs') / run.name / path.relative_to(run)))
        digest = sha256(local)
        shutil.copy2(local, partial)
        if sha256(partial) != digest:
            raise IOError('Backup checksum mismatch; prior backup was preserved')
        partial.replace(destination)
    destination.with_suffix('.zip.sha256').write_text(f'{digest}  {name}\n')
    print(f'[backup] verified {destination.name}: {digest}', flush=True)
    return destination


def run_pipeline(config_path, backup_dir=None, *, prepared=False):
    cfg = load_yaml(config_path)
    run = Path(cfg['run_dir'])
    if run.exists():
        if not prepared:
            raise FileExistsError('Run exists; choose a fresh run_dir or --prepared for a new inspected dataset')
        validate(cfg)
        if (run / 'pipeline_status.json').exists() or any(
                (run / name).exists() for name in ('adapter_overfit', 'adapter_joint', 'adapter_extraction', 'zero_shot')):
            raise FileExistsError('Partial/completed training exists; preserve it and choose a fresh run_dir')
    elif prepared:
        raise FileNotFoundError('--prepared requires a prepared and inspected dataset')
    if backup_dir and Path(backup_dir).resolve().is_relative_to(run.resolve()):
        raise ValueError('Backup directory must be outside the run directory')
    # Logs live beside the run until prepare succeeds, so prepare cannot see an
    # already-created run directory. They are then moved into the run bundle.
    log_dir = run.parent / f'.{run.name}-pipeline-logs-{uuid.uuid4().hex[:8]}'
    log_dir.mkdir(parents=True)
    run_id, completed = uuid.uuid4().hex[:8], []
    source = environment()
    for stage in STAGES:
        if prepared and stage == 'prepare':
            continue
        print(f'\n[pipeline] {stage}', flush=True)
        log_path = log_dir / f'{stage}.log'
        try:
            execute(stage_command(stage, cfg, config_path), log_path)
        except BaseException as error:
            if run.exists():
                save_json(run / 'pipeline_status.json', {'run_id':run_id, 'status':
                          'interrupted' if isinstance(error, KeyboardInterrupt) else 'failed',
                          'stage':stage, 'completed':completed, 'error':str(error), 'config':cfg})
                target = run / 'pipeline_logs'
                target.mkdir(exist_ok=True)
                for path in log_dir.glob('*.log'):
                    shutil.copy2(path, target / path.name)
                save_json(run / 'pipeline_source.json', source)
                if backup_dir:
                    try:
                        backup_run(run, backup_dir, run_id)
                    except Exception as backup_error:
                        print(f'[backup] FAILED: {backup_error}; preserve local run {run}', flush=True)
            raise
        completed.append(stage)
        target = run / 'pipeline_logs'
        target.mkdir(exist_ok=True)
        shutil.copy2(log_path, target / log_path.name)
        save_json(run / 'pipeline_source.json', source)
        save_json(run / 'pipeline_status.json', {'run_id':run_id, 'status':
                  'complete' if stage == STAGES[-1] else 'running',
                  'stage':stage, 'completed':completed, 'config':cfg})
        if backup_dir:
            try:
                backup_run(run, backup_dir, run_id)
            except Exception as error:
                save_json(run / 'pipeline_status.json', {'run_id':run_id, 'status':'backup_failed',
                          'stage':stage, 'completed':completed, 'error':str(error), 'config':cfg})
                raise
    shutil.rmtree(log_dir)
    return run

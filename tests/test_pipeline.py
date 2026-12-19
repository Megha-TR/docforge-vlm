import json
import subprocess
import sys
from zipfile import ZipFile

import pytest
import yaml

from docforge.joint import pipeline


@pytest.mark.parametrize('failure_stage', ['overfit', None])
def test_pipeline_stops_on_gate_failure_and_preserves_verified_bundle(tmp_path, monkeypatch, failure_stage):
    run = tmp_path / 'run'
    config = tmp_path / 'config.yaml'
    config.write_text(yaml.safe_dump({'run_dir':str(run)}))
    called = []
    def command(stage, cfg, config_path):
        called.append(stage)
        code = ("from pathlib import Path; import sys; "
                f"root=Path({str(run)!r}); root.mkdir(exist_ok=True); "
                f"(root / {stage!r}).write_text('observed stage'); "
                f"print({stage!r},flush=True); sys.exit({7 if stage == failure_stage else 0})")
        return [sys.executable, '-u', '-c', code]
    monkeypatch.setattr(pipeline, 'stage_command', command)
    backup = tmp_path / 'backups'
    if failure_stage:
        with pytest.raises(subprocess.CalledProcessError):
            pipeline.run_pipeline(config, backup)
        assert called == ['prepare','check','preflight','overfit']
        assert not (run / 'baseline').exists()
    else:
        assert pipeline.run_pipeline(config, backup) == run
        assert called == list(pipeline.STAGES)
    status = json.loads((run / 'pipeline_status.json').read_text())
    assert status['status'] == ('failed' if failure_stage else 'complete')
    bundle = next(backup.glob('*.zip'))
    assert bundle.with_suffix('.zip.sha256').read_text().startswith(pipeline.sha256(bundle))
    with ZipFile(bundle) as archive:
        saved = json.loads(archive.read('outputs/run/pipeline_status.json'))
        assert saved['status'] == status['status']
        assert 'outputs/run/pipeline_logs/overfit.log' in archive.namelist()
    with pytest.raises(FileExistsError):
        pipeline.run_pipeline(config, backup)


def test_backup_mismatch_preserves_prior_archive(tmp_path, monkeypatch):
    run = tmp_path / 'run'
    run.mkdir()
    (run / 'data.txt').write_text('first')
    destination = pipeline.backup_run(run, tmp_path / 'backup', 'stable-id')
    original = destination.read_bytes()
    (run / 'data.txt').write_text('second')
    sha256 = pipeline.sha256
    monkeypatch.setattr(pipeline, 'sha256', lambda p: 'corrupt' if str(p).endswith('.partial') else sha256(p))
    with pytest.raises(IOError, match='checksum mismatch'):
        pipeline.backup_run(run, tmp_path / 'backup', 'stable-id')
    assert destination.read_bytes() == original


def test_interruption_terminates_the_child_process(tmp_path, monkeypatch):
    processes = []
    popen = subprocess.Popen
    def capture(*args, **kwargs):
        process = popen(*args, **kwargs)
        processes.append(process)
        return process
    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt()
    monkeypatch.setattr(pipeline.subprocess, 'Popen', capture)
    monkeypatch.setattr(pipeline, 'print', interrupt, raising=False)
    with pytest.raises(KeyboardInterrupt):
        pipeline.execute([sys.executable, '-u', '-c', 'import time; print("ready",flush=True); time.sleep(60)'], tmp_path/'log')
    assert len(processes) == 1 and processes[0].poll() is not None

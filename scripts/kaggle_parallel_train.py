"""Two independent GPU jobs, unchanged per-model protocol and checkpoint format."""
import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import psutil

from src.training.budget import load_epoch_limit
from src.training.checkpoint_files import checkpoint_present
from src.utils.cloud_package import file_sha
from src.utils.cloud_recovery import export_recovery
from src.utils.durable_backup import require_durable_receipt

ROOT = Path(__file__).resolve().parents[1]


def assignment(pending, occupied):
    return [(gpu, pending[i]) for i, gpu in enumerate(g for g in (0, 1) if g not in occupied)
            if i < len(pending)]


def epoch_events(tail, text, variant):
    """The trainer emits its epoch JSON only after latest/best have committed."""
    lines = (tail+text).split('\n')
    events = []
    for line in lines[:-1]:
        try:
            item = json.loads(line)
        except ValueError:
            continue
        if (isinstance(item, dict) and item.get('model') == variant
                and type(item.get('epoch')) is int and 1 <= item['epoch'] <= 50):
            events.append(item['epoch'])
    if len(lines[-1]) > 1024*1024:
        raise ValueError('unexpected unbounded trainer log line')
    return events, lines[-1]


def save_epoch_output(root, recovery, completed_epochs):
    sha = export_recovery(root, recovery)
    if file_sha(recovery) != sha or recovery.with_name(recovery.name+'.sha256').read_text().strip() != sha:
        raise IOError('epoch output checksum verification failed')
    receipt = {'status': 'KAGGLE_OUTPUT_SAVED', 'completed_epochs': dict(completed_epochs),
               'archive': str(recovery), 'sha256': sha, 'saved_unix': time.time(),
               'external_backup_verified': False, 'test_used': False}
    target = root/'reports/CLOUD_EPOCH_OUTPUT.json'
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix('.writing')
    temporary.write_text(json.dumps(receipt, indent=2)+'\n')
    os.replace(temporary, target)
    print('EPOCH_OUTPUT_SAVED', json.dumps(receipt), flush=True)
    return receipt


def durable_upload(root, python, handle, *, initial=False):
    if initial:
        timeout = 300
    else:
        receipt = require_durable_receipt(root, handle)
        timeout = max(1, min(240, int(900-(time.time()-receipt['snapshot_unix']))))
    result = subprocess.run([str(python), '-m', 'src.utils.durable_backup',
                             '--root', str(root), '--handle', handle], cwd=root,
                            env=dict(os.environ, PYTHONPATH=str(root)), timeout=timeout)
    if result.returncode != 0:
        raise RuntimeError('durable backup did not verify; preserve runtime checkpoints')
    return require_durable_receipt(root, handle)


def run(storage, deadline, backup_python=None, backup_handle=None, *, output_only=False,
        microbatch=False, runtime_speed=False):
    assert load_epoch_limit(ROOT, 150) == 50
    gate = json.loads((ROOT/'reports/CLOUD_PREFLIGHT.json').read_text())
    parity = json.loads((ROOT/'reports/CLOUD_CACHE_PARITY.json').read_text())
    assert gate['status'] == parity['status'] == 'PASS'
    assert json.loads((ROOT/'docs/rights_record.reviewed.json').read_text())['private_cloud_confirmed']
    assert checkpoint_present(ROOT/'checkpoints/model1/last.pt')
    inventory = subprocess.check_output(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'], text=True).splitlines()
    assert len(inventory) == 2 and all('T4' in name for name in inventory)
    for proc in psutil.process_iter(['pid', 'cmdline', 'cwd']):
        command = proc.info['cmdline'] or []
        if proc.info['cwd'] == str(ROOT) and any(module in command for module in
                ('scripts.train', 'scripts.train_t4_cached', 'scripts.train_t4_microbatch', 'scripts.train_t4_speed', 'scripts.kaggle_train')):
            raise RuntimeError('An existing owned trainer must be stopped before dual-GPU launch')
    pending = ['model1', 'model2', 'model3']
    jobs = {}
    state = {'status': 'RUNNING_TWO_INDEPENDENT_GPUS', 'models': {}, 'test_used': False,
             'max_total_epochs': 50, 'parallelism': 'separate model per GPU; not DDP'}
    state['backup_mode'] = 'KAGGLE_OUTPUT_ONLY' if output_only else 'VERIFIED_PRIVATE_REMOTE'
    if runtime_speed:
        from src.utils.t4_speed_io import POLICY_NAME
        state['execution_policy'] = POLICY_NAME
    elif microbatch:
        from src.training.t4_batch_policy import POLICY_NAME
        state['execution_policy'] = POLICY_NAME
    else:
        state['execution_policy'] = 'ORIGINAL_BATCH2'
    recovery = ROOT.parent/'DOANTN_RECOVERY.zip'
    state_path = ROOT/'cloud_training_state.json'

    def persist():
        state['active_models'] = {str(gpu): job['variant'] for gpu, job in jobs.items()}
        temporary = state_path.with_suffix('.writing')
        temporary.write_text(json.dumps(state, indent=2)+chr(10))
        os.replace(temporary, state_path)

    last_backup = 0.0
    last_remote_attempt = 0.0
    last_remote_success = 0.0
    failed = False
    completed_epochs = {}
    pending_epoch_output = False
    try:
        if not output_only:
            # Default mode still requires a real external backup before any child.
            state['durable_backup'] = durable_upload(ROOT, backup_python, backup_handle, initial=True)
            last_remote_attempt = time.monotonic()
            last_remote_success = time.monotonic()-(time.time()-state['durable_backup']['snapshot_unix'])
        else:
            print('KAGGLE_OUTPUT_ONLY: save version with outputs or download recovery before runtime reset', flush=True)
        while pending or jobs:
            if not output_only:
                require_durable_receipt(ROOT, backup_handle)
            if time.time() >= deadline:
                state['status'] = 'PAUSED_SESSION_LIMIT'
                break
            for gpu, variant in assignment(pending, jobs):
                checkpoint = ROOT/f'checkpoints/{variant}/last.pt'
                trainer_module = ('scripts.train_t4_speed' if runtime_speed else
                                  'scripts.train_t4_microbatch' if microbatch else 'scripts.train_t4_cached')
                command = [sys.executable, '-m', trainer_module, variant,
                           '--rights-record', str(ROOT/'docs/rights_record.reviewed.json'),
                           '--storage-root', str(storage)]
                if checkpoint_present(checkpoint):
                    command.append('--resume')
                assert variant != 'model1' or '--resume' in command
                log = ROOT.parent/f'{variant}_dual_t4.log'
                output = log.open('a', encoding='utf-8')
                offset = log.stat().st_size
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED='1',
                           OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')
                if runtime_speed:
                    from src.utils.t4_speed_io import cpu_plan
                    threads=str(cpu_plan()['threads_per_model'])
                    env.update(OMP_NUM_THREADS=threads,MKL_NUM_THREADS=threads)
                process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=output, stderr=subprocess.STDOUT)
                jobs[gpu] = {'variant': variant, 'process': process, 'output': output,
                             'log': log, 'offset': offset, 'log_tail': ''}
                pending.remove(variant)
                print('DUAL_GPU_START', gpu, variant, 'RESUME' if '--resume' in command else 'FIRST_REGISTERED_RUN', flush=True)
                persist()
            for gpu, job in list(jobs.items()):
                with job['log'].open(encoding='utf-8') as stream:
                    stream.seek(job['offset'])
                    text = stream.read()
                    job['offset'] = stream.tell()
                if text:
                    print(f"GPU{gpu} {job['variant']} "+text, end='', flush=True)
                if output_only:
                    events, job['log_tail'] = epoch_events(job['log_tail'], text, job['variant'])
                    if events:
                        completed_epochs[job['variant']] = max(events)
                        pending_epoch_output = True
                code = job['process'].poll()
                if code is None:
                    continue
                job['output'].close()
                state['models'][job['variant']] = {'returncode': code, 'gpu': gpu}
                if code != 0:
                    failed = True
                    state['status'] = 'STOPPED_ERROR'
                    break
                checkpoint = ROOT/f"checkpoints/{job['variant']}/last.pt"
                assert file_sha(checkpoint) == checkpoint.with_name(checkpoint.name+'.sha256').read_text().strip()
                with (checkpoint.parent/'history.csv').open() as stream:
                    rows = list(csv.DictReader(stream))
                assert rows and int(rows[-1]['epoch']) <= 50
                state['models'][job['variant']].update(status='COMPLETE', epochs=int(rows[-1]['epoch']))
                del jobs[gpu]
                last_remote_success = 0.0  # Immediately persist a completed model externally.
                persist()
            if failed:
                break
            if output_only and pending_epoch_output:
                try:
                    state['epoch_output'] = save_epoch_output(ROOT, recovery, completed_epochs)
                    pending_epoch_output = False
                    last_backup = time.monotonic()
                    persist()
                except (IOError, ValueError, FileNotFoundError) as error:
                    print('EPOCH_OUTPUT_RETRY_NEXT_POLL', type(error).__name__, flush=True)
            if time.monotonic()-last_backup >= 300:
                try:
                    print('RECOVERY_COMMITTED', export_recovery(ROOT, recovery), flush=True)
                    last_backup = time.monotonic()
                except (IOError, ValueError, FileNotFoundError) as error:
                    print('RECOVERY_RETRY_NEXT_POLL', str(error), flush=True)
            if (not output_only and time.monotonic()-last_remote_success >= 600
                    and time.monotonic()-last_remote_attempt >= 60):
                last_remote_attempt = time.monotonic()
                try:
                    receipt = durable_upload(ROOT, backup_python, backup_handle)
                    state['durable_backup'] = receipt
                    last_remote_success = time.monotonic()-(time.time()-receipt['snapshot_unix'])
                    print('REMOTE_RECOVERY_COMMITTED', receipt['handle'], receipt['version'],
                          receipt['sha256'], flush=True)
                except (RuntimeError, subprocess.TimeoutExpired):
                    print('REMOTE_RECOVERY_RETRY; previous external version retained', flush=True)
                    require_durable_receipt(ROOT, backup_handle)
            time.sleep(5)
        if not pending and not jobs:
            state['status'] = 'ALL_MODELS_COMPLETED_TEST_LOCKED'
    except KeyboardInterrupt:
        state['status'] = 'PAUSED_INTERRUPT'
        raise
    except Exception:
        state['status'] = 'PAUSED_ERROR_OR_DURABLE_BACKUP'
        raise
    finally:
        for job in jobs.values():
            if job['process'].poll() is None:
                job['process'].terminate()
                job['process'].wait(timeout=60)
            job['output'].close()
        persist()
        print('RECOVERY_COMMITTED', export_recovery(ROOT, recovery), flush=True)
        if not output_only:
            try:
                durable_upload(ROOT, backup_python, backup_handle, initial=True)
            except (RuntimeError, subprocess.TimeoutExpired):
                print('FINAL_REMOTE_BACKUP_FAILED; keep runtime and last verified remote version', flush=True)
    if failed:
        raise RuntimeError('Owned GPU trainer stopped; inspect dual_t4 logs; checkpoints preserved')
    print(json.dumps(state, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--storage', type=Path, required=True)
    parser.add_argument('--deadline-unix', type=float, required=True)
    parser.add_argument('--backup-python', type=Path,
                        help='Kaggle host Python with kagglehub; numerical trainer remains isolated')
    parser.add_argument('--backup-handle')
    parser.add_argument('--output-only', action='store_true',
                        help='User-selected Kaggle Output mode; no automatic external backup')
    parser.add_argument('--microbatch', action='store_true', help='Use measured T4 coalescing adapter')
    parser.add_argument('--runtime-speed',action='store_true',help='Use CPU/validation/checkpoint speed adapter')
    args = parser.parse_args()
    if not args.output_only and (args.backup_python is None or args.backup_handle is None):
        parser.error('Default mode requires --backup-python and --backup-handle')
    run(args.storage, args.deadline_unix, args.backup_python, args.backup_handle,
        output_only=args.output_only, microbatch=args.microbatch, runtime_speed=args.runtime_speed)

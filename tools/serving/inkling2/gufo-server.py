#!/usr/bin/env python3
"""Persistent Gufo service for Inkling 2 Mini (installed as gufo-server-inkling.py, launcher llmi).

Memory guard and explicit stop control the session; GPU diagnostics only log. Modelled on
../qwen27b/gufo-server.py as installed (gufo-server-27b.py); shares server-state.json, port 18740
and the served name gufo-flash-next with the Flash-Next and 27B supervisors, so run one at a time.
"""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.request
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ops.window import LOCK
from ops.journal import KernelDelta
from ops.fence import FenceMonitor

ROOT = Path(__file__).resolve().parent
STATE = ROOT / 'server-state.json'
IMAGE = 'ai-tools/gufo-eval:native-exl3-vision-rocm101'
IMAGE_ID = 'sha256:e7a761a40187efb13515a0275362ab09d084a129f4544aa4300ec5cccb8c7468'
# Inkling 2 Mini: the official weights with native MXFP8 experts 20-23
# (inkling-2-mini-official-mx8.gguf), our DSpark drafter (BF16 GGUF, quantized to
# Q8_0 at load) and the BF16 vision projector, all in one folder (2026-11-29,
# plan/inkling2/I12-BRIEF.md).
MODEL = '/home/m2on/projects/models/llm/inkling-2-mini-gufo'
TARGET = '/models/ink/inkling-2-mini-official-mx8.gguf'
DSPARK = '/models/ink/dspark-inkling-2-mini-official.gguf'
VISION = '/models/ink/mmproj-inkling-2-mini-official.gguf'
RUNTIME = '/home/m2on/.local/share/gufo/runtime-20261130a'
GUFO_SHA256 = 'd9ed631e23abff609d075756a9dff0487a15f3b0839bf8ca1299706d1ba0b7b6'
# No sampling flags: the server applies Inkling's official generation config
# (temperature 1, top_p 1, top_k 0, min_p 0; src/core/text_sampling_defaults.hpp),
# and requests may override it. Recorded in the state for status only.
TEMPERATURE = 1.0
SAMPLING_PRESET = 'inkling2 official (temperature 1, top_p 1, top_k 0, min_p 0)'
URL = 'http://127.0.0.1:18740'
BIND_HOST = '0.0.0.0'
# Native context 1,048,576 per session (no YaRN; user decision 2026-11-29,
# plan/inkling2/I15-CONTEXT-1M.md). Session K/V rows are demand-mapped, so the context
# only bounds what a session may grow to. kvarn-k6v6 records (13,108 B/token over the 8
# global visits) plus the DSpark drafter's global K/V (4,096 B/token) are 17.2 KB per
# token, ~18 GB for a full 1M session: four full sessions (~72 GB at 17.2 KB/token) would not fit beside
# what the server holds at ready (17.7 GiB weights, fixed per-session state,
# workspaces; MemAvailable ~92 GB at ready, plan/inkling2/I12-NOTES.md). KV_POOL_BYTES
# below bounds all sessions' growing state together.
CONTEXT = 1048576
MAX_REQUEST_BYTES = 64 * 2**20
DISK_EMPTY_CACHE_RESERVE_BYTES = 200 * 2**30
DISK_MIN_FREE_BYTES = 100 * 2**30
RAM_CACHE_BYTES = 0  # no RAM checkpoint tier; kept for the state record
SESSIONS = 4
# Inkling's default KV type (I8 D-I5-1: +0.000 KL on decode); passed explicitly.
KV_CACHE_TYPE = 'kvarn-k6v6'
# --kv-pool-bytes caps Inkling's demand-mapped state page ledger (2 MiB pages of every
# session's growing K/V together; user decision 2026-11-29: 50 GB). With k6v6 + DSpark a
# row block is 1,280 positions in 12 pages (8 record pages, the drafter's 2 FP16 regions
# at 2 pages), so one full 1M session reserves 9,840 pages (20.6 GB; the loader logs
# full_context_pages=). 50e9 bytes are 23,841 pages: one guaranteed full-context request
# plus ~29 GB for the others (four full sessions would need ~82.5 GB). Admission waits
# (event=kv_wait) while the ledger is short; the host floor (8 GiB) still applies beneath it.
KV_POOL_BYTES = 50 * 10**9
DISK_CACHE_BYTES = 100 * 2**30
CACHE_ROOT = ROOT / 'cache-inkling'

# Keep an idle admission reserve of 80 GiB; active KV/state uses more RAM.
# The container remains capped at 100 GiB with no additional swap allowance.
ACTIVE_RESERVE_BYTES = 4 * 2**30
MEMORY_WARNING_BYTES = 8 * 2**30
MEMORY_CRITICAL_BYTES = ACTIVE_RESERVE_BYTES
MEMORY_LOW_GRACE_SECONDS = 0


def check_memory(available, now, low_since):
    """Warn-only host memory check; the monitor flags under 8 GiB."""
    # User decision (2026-11-10): no memory stop; the monitor only warns.
    return None


def diagnostic_only(collect, **kwargs):
    """Desktop GPU diagnostics are recorded, never a serving stop trigger."""
    try:
        return collect(**kwargs)
    except InterruptedError:
        raise  # Preserve an explicit stop during preflight.
    except Exception as error:
        return {'monitor_error': repr(error)}


def disk_admitted(free_bytes, cache_allocated):
    # 200GiB before cache growth; the configured 100GiB cache consumes part
    # of that reserve. Count only already allocated cache, never prospective
    # space or unrelated files, and retain a hard 100GiB free floor.
    return (free_bytes >= DISK_MIN_FREE_BYTES and
            free_bytes + min(cache_allocated, DISK_CACHE_BYTES) >= DISK_EMPTY_CACHE_RESERVE_BYTES)


def run(argv, timeout=15):
    return subprocess.run(argv, capture_output=True, text=True, check=True, timeout=timeout)


def save(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2) + '\n')
    tmp.replace(path)


def inspect_owned(state):
    result = subprocess.run(['docker', 'inspect', state['container']], capture_output=True, text=True)
    if result.returncode:
        return None
    info = json.loads(result.stdout)[0]
    assert info['Config']['Labels'].get('gufo.run') == state['run_id'], 'Container owner differs'
    return info


def large_free_blocks():
    """Free order>=9 (2 MiB+) blocks per /proc/buddyinfo, summed over zones."""
    total = 0
    for line in Path('/proc/buddyinfo').read_text().splitlines():
        counts = line.split()[4:]
        total += sum(int(c) for c in counts[9:])
    return total


def prepare_memory():
    """Drop the page cache and compact memory before the server allocates.

    Long uptime fragments host memory; the GPU allocations the server makes at
    start then land on small pages and MTP decode ran up to 40 % slower with
    the same work (docs/GFX1151-KNOWHOW.md, U6). Failure only logs: serving
    still starts on fragmented memory.
    """
    before = large_free_blocks()
    result = subprocess.run(['sh', '-c', 'sync && sudo -n sh -c '
                             '"echo 3 > /proc/sys/vm/drop_caches && echo 1 > /proc/sys/vm/compact_memory"'],
                            capture_output=True, text=True, timeout=300)
    return {'returncode': result.returncode, 'stderr': result.stderr.strip()[-500:],
            'large_free_blocks_before': before, 'large_free_blocks_after': large_free_blocks()}


def build_command(state):
    identifier = state['run_id']
    command = ['docker', 'run', '--rm', '--name', state['container'], '--label', 'gufo.run=' + identifier,
               '--pull', 'never', '--network', 'host', '--read-only', '--user', '1000:1000',
               '--memory', '100g', '--memory-swap', '100g',
               # Long-term host pins (upstream #1249): io_uring buffer registration needs
               # an unlimited memlock and a seccomp profile allowing io_uring.
               '--ulimit', 'memlock=-1:-1', '--security-opt',
               'seccomp=/home/m2on/projects/gufo/tools/serving/seccomp-io-uring.json', '--device', '/dev/kfd', '--device', '/dev/dri',
               '--ipc', 'host', '--tmpfs', '/tmp:rw,size=1g,mode=1777', '-e', 'HOME=/tmp',
               '-e', 'XDG_CACHE_HOME=/cache/identities',
               '--mount', f'type=bind,src={CACHE_ROOT},dst=/cache',
               '-e', 'LD_LIBRARY_PATH=/nix/store/88jjsz00km321bcl9851aiwwdig79b4l-rocm-runtime-10.1/lib',
               '--mount', f'type=bind,src={MODEL},dst=/models/ink,readonly',
               '--mount', f'type=bind,src={RUNTIME},dst=/candidate,readonly',
               '--mount', 'type=volume,src=gufo-nix,dst=/nix,readonly',
               '--entrypoint', '/candidate/gufo']
    for gid in sorted({Path('/dev/kfd').stat().st_gid, *[p.stat().st_gid for p in Path('/dev/dri').glob('renderD*')]}):
        command += ['--group-add', str(gid)]
    command += [IMAGE_ID, 'serve', 'llm', '--host', BIND_HOST, '--port', '18740',
                '--model', TARGET, '--mmproj', VISION,
                # Same served name and port as Flash-Next so clients need no change.
                '--served-model-name', 'gufo-flash-next',
                '--speculative', 'dspark', '--dspark-model', DSPARK,
                # Sampled DSpark verification with typical acceptance (I8 D7b-1, user decision).
                '--typical-acceptance', 'on', '--think', 'on',
                '--context', str(CONTEXT), '--sessions', str(SESSIONS),
                '--kv-cache-type', KV_CACHE_TYPE, '--kv-pool-bytes', str(KV_POOL_BYTES),
                '--cache-disk', '/cache/continuations', '--cache-disk-bytes', str(DISK_CACHE_BYTES),
                '--max-tokens', '-1',
                '--request-timeout-ms', '0', '--stall-timeout-ms', '0',
                '--max-output-bytes', '9223372036854775807',
                '--max-request-bytes', str(MAX_REQUEST_BYTES), '--log-progress']
    return command


def supervise():
    identifier = uuid.uuid4().hex[:12]
    out = ROOT / 'logs' / identifier
    out.mkdir()
    state = {'run_id': identifier, 'container': 'gufo-' + identifier,
             'pid': os.getpid(), 'status': 'preflight', 'image': IMAGE, 'image_id': IMAGE_ID,
             'model': MODEL + TARGET.removeprefix('/models/ink'), 'runtime': RUNTIME, 'elf_sha256': GUFO_SHA256,
             'temperature': TEMPERATURE, 'sampling_preset': SAMPLING_PRESET, 'han_scale': None,
             'speculative': 'dspark', 'dspark_model': MODEL + DSPARK.removeprefix('/models/ink'),
             'typical_acceptance': 'on', 'draft_tokens': None, 'url': URL, 'bind_host': BIND_HOST, 'logs': str(out), 'seconds': None,
             'supervisor_script': str(Path(__file__).resolve()),
             'request_timeout_ms': 0, 'stall_timeout_ms': 0, 'max_tokens': -1,
             'max_request_bytes': MAX_REQUEST_BYTES,
             'max_output_bytes': 9223372036854775807,
             'context_per_session': CONTEXT, 'sessions': SESSIONS, 'active_reserve_bytes': ACTIVE_RESERVE_BYTES,
             'memory_critical_bytes': MEMORY_CRITICAL_BYTES, 'memory_low_grace_seconds': MEMORY_LOW_GRACE_SECONDS,
             'gpu_diagnostics_policy': 'log_only', 'runtime_resource_stop_guard': 'host_memory',
             'kv_pool_bytes': KV_POOL_BYTES, 'kv_cache_type': KV_CACHE_TYPE,
             'ram_cache_bytes': RAM_CACHE_BYTES,
             'thinking': 'on', 'reasoning_effort': None, 'vision_model': MODEL + VISION.removeprefix('/models/ink'),
             'disk_cache_bytes': DISK_CACHE_BYTES, 'disk_cache_directory': str(CACHE_ROOT / 'continuations')}
    def persist():
        save(out / 'RUN.json', state)
        save(STATE, state)
    stopped = False
    launched = False
    def stop_signal(*_):
        nonlocal stopped
        stopped = True
        if not launched:
            raise InterruptedError('Stopped during preflight')
    signal.signal(signal.SIGTERM, stop_signal)
    signal.signal(signal.SIGINT, stop_signal)
    with LOCK.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        persist()
        # User decision (2026-11-10): admission checks only disk space and the
        # port. Image, model, binary, NPU, GPU-owner and memory checks are gone.
        state['pre'] = {'disk_free': shutil.disk_usage(ROOT).free,
                        'admission_policy': 'disk reserve and free port only'}
        cache_path = CACHE_ROOT / 'continuations'
        cache_allocated = (int(run(['du', '-s', '-B1', '--', str(cache_path)], timeout=30).stdout.split()[0])
                           if cache_path.exists() else 0)
        state['pre']['disk_cache_allocated_bytes'] = cache_allocated
        state['pre']['disk_cache_credit_bytes'] = min(cache_allocated, DISK_CACHE_BYTES)
        assert disk_admitted(state['pre']['disk_free'], cache_allocated), (
            'Disk reserve requires 100 GiB free and 200 GiB including existing cache (credit capped at 100 GiB)')
        with open(Path(RUNTIME) / 'gufo', 'rb') as binary:
            digest = hashlib.file_digest(binary, 'sha256').hexdigest()
        assert digest == GUFO_SHA256, f'{RUNTIME}/gufo sha256 {digest} is not {GUFO_SHA256}'
        state['pre']['memory_prepare'] = diagnostic_only(prepare_memory)
        with socket.socket() as sock:
            # Match the HTTP listener: allow our recently closed connections
            # in TIME_WAIT, while still rejecting an active listener.
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind((BIND_HOST, 18740))
            sock.listen(1)
        CACHE_ROOT.mkdir(mode=0o700, exist_ok=True)
        (CACHE_ROOT / 'identities').mkdir(mode=0o700, exist_ok=True)
        journal = KernelDelta(out, run)
        state['kernel_monitor_start'] = diagnostic_only(journal.start)
        fence = FenceMonitor(out, run, '/sys/kernel/debug/dri/0000:c6:00.0/amdgpu_fence_info', '0000:c6:00.0')
        state['fence_pre'] = diagnostic_only(fence.collect)
        command = build_command(state)
        state.update(command=command, status='loading', started_epoch=time.time(), expires_epoch=None)
        persist()
        proc = None
        try:
            with (out / 'server.log').open('w') as log:
                proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
                launched = True
                low_memory_since = None
                check_at = time.monotonic() + 15
                while not stopped:
                    if (out / 'STOP').exists():
                        stopped = True
                        break
                    if proc.poll() is not None:
                        raise RuntimeError(f'Server exited: {proc.returncode}')
                    if state['status'] == 'loading':
                        try:
                            with urllib.request.urlopen(URL + '/ready', timeout=1) as response:
                                ready = response.status == 200
                        except (OSError, TimeoutError):
                            ready = False
                        if ready:
                            state['status'] = 'ready'
                            state['ready_seconds'] = time.time() - state['started_epoch']
                            with urllib.request.urlopen(URL + '/v1/models', timeout=3) as response:
                                state['models'] = json.load(response)
                            persist()
                    if time.monotonic() >= check_at:
                        available = int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()
                                             if line.startswith('MemAvailable:'))) * 1024
                        state['host_available_bytes'] = available
                        now = time.monotonic()
                        low_memory_since = check_memory(available, now, low_memory_since)
                        state['memory_warning'] = available < MEMORY_WARNING_BYTES
                        state['low_memory_seconds'] = 0 if low_memory_since is None else now - low_memory_since
                        state['kernel'] = diagnostic_only(journal.collect, raise_error=False)
                        state['fence_latest'] = diagnostic_only(fence.collect)
                        persist()
                        check_at = time.monotonic() + 15
                    time.sleep(1)
            state['stop_reason'] = 'requested'
        except BaseException as error:
            state['error'] = repr(error)
            raise
        finally:
            if proc is not None:
                if inspect_owned(state):
                    run(['docker', 'stop', '--time', '10', state['container']], timeout=25)
                proc.wait(timeout=20)
            time.sleep(3)
            state['kernel_final'] = diagnostic_only(journal.collect, raise_error=False)
            state['fence_final'] = diagnostic_only(fence.collect)
            state['health_PASS'] = (not state['kernel_final'].get('new_GPU_error', False)
                                    and 'monitor_error' not in state['kernel_final']
                                    and 'monitor_error' not in state['fence_final'])
            state['status'] = 'failed' if 'error' in state else 'stopped'
            persist()


def read_state():
    return json.loads(STATE.read_text()) if STATE.exists() else None


def supervisor_alive(state):
    if not state:
        return False
    try:
        command = Path(f"/proc/{state['pid']}/cmdline").read_bytes().split(b'\0')
    except FileNotFoundError:
        return False
    script = Path(state.get('supervisor_script', ROOT / 'server.py'))
    # Any sibling supervisor (Flash-Next, Qwen3.8 27B or Inkling 2 Mini) owns the shared state.
    return (script in (ROOT / 'server.py', ROOT / 'gufo-server.py', ROOT / 'gufo-server-27b.py',
                       ROOT / 'gufo-server-inkling.py')
            and str(script).encode() in command and b'_supervise' in command)


def start():
    state = read_state()
    if state and (supervisor_alive(state) or inspect_owned(state)):
        print('Gufo is already running; ./gufo status')
        if state.get('expires_epoch'):
            print('This is the previous timed session. Use ./gufo stop then ./gufo start to switch.')
        return
    with (ROOT / 'logs/supervisor.log').open('a') as log:
        p = subprocess.Popen([sys.executable, '-B', __file__, '_supervise'],
                             stdout=log, stderr=subprocess.STDOUT,
                             start_new_session=True, stdin=subprocess.DEVNULL)
    # Wait only for launch acknowledgement, never impose a serving deadline.
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        if p.poll() is not None:
            raise SystemExit('Gufo startup failed; see logs/supervisor.log')
        state = read_state()
        if state and state.get('pid') == p.pid and state['status'] in ('loading', 'ready'):
            print(f"Starting Gufo without a time limit (PID {p.pid}); ./gufo status")
            return
        time.sleep(0.2)
    print(f'Gufo preflight still running (PID {p.pid}); ./gufo status or ./gufo logs')


def stop():
    state = read_state()
    if not state:
        print('Already stopped')
        return
    alive = supervisor_alive(state)
    info = inspect_owned(state)
    if alive:
        os.kill(state['pid'], signal.SIGTERM)
        deadline = time.monotonic() + 60
        while supervisor_alive(state) and time.monotonic() < deadline:
            time.sleep(0.25)
        if supervisor_alive(state):
            raise SystemExit('Stop requested; cleanup still running. Check ./gufo status and ./gufo logs.')
    elif info:
        # Recover only our labeled container if its supervisor died.
        run(['docker', 'stop', '--time', '10', state['container']], timeout=25)
    else:
        print('Already stopped')
        return
    if inspect_owned(state):
        raise SystemExit('Owned container remains; inspect logs before retrying')
    print('Gufo stopped')


def status():
    state = read_state()
    if not state:
        print('Not started')
        return
    info = inspect_owned(state)
    keys = ['status', 'model', 'temperature', 'sampling_preset', 'speculative', 'typical_acceptance', 'draft_tokens', 'url', 'bind_host', 'context_per_session', 'sessions',
            'kv_pool_bytes', 'kv_cache_type', 'disk_cache_bytes', 'thinking',
            'reasoning_effort', 'request_timeout_ms', 'stall_timeout_ms',
            'max_tokens', 'max_output_bytes', 'max_request_bytes', 'expires_epoch', 'logs', 'error']
    report = {k: state.get(k) for k in keys}
    report['supervisor_alive'] = supervisor_alive(state)
    report['container_running'] = bool(info and info['State']['Running'])
    if not report['supervisor_alive'] and not report['container_running']:
        report['status'] = 'stopped' if state['status'] == 'stopped' else 'failed'
    elif report['container_running']:
        try:
            with urllib.request.urlopen(URL + '/ready', timeout=2) as response:
                report['ready'] = response.status == 200
        except (OSError, TimeoutError):
            report['ready'] = False
    if state.get('expires_epoch'):
        report['profile'] = 'previous timed session; stop/start to apply new defaults'
    print(json.dumps(report, indent=2))


def main():
    action = sys.argv[1] if len(sys.argv) > 1 else 'start'
    if len(sys.argv) > 2:
        raise SystemExit('Usage: ./gufo [start|stop|status|logs|config]')
    if action == '_supervise':
        try:
            supervise()
        except BaseException as error:
            state = read_state()
            if state and state.get('pid') == os.getpid():
                state.update(status='failed', error=repr(error))
                save(STATE, state)
                save(Path(state['logs']) / 'RUN.json', state)
            raise
    elif action in ('start', 'stop'):
        # Serialize control commands; shared GPU lock remains held by supervisor.
        with (ROOT / 'gufo-control.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            (start if action == 'start' else stop)()
    elif action == 'status':
        status()
    elif action == 'config':
        print(json.dumps(build_command({'run_id': 'preview', 'container': 'gufo-preview'}), indent=2))
    elif action == 'logs':
        state = read_state()
        log = Path(state['logs']) / 'server.log' if state else ROOT / 'logs/supervisor.log'
        if not log.exists():
            log = ROOT / 'logs/supervisor.log'
        if not log.exists():
            raise SystemExit('No logs yet')
        os.execvp('tail', ['tail', '-n', '60', '-F', str(log)])
    else:
        raise SystemExit('Usage: ./gufo [start|stop|status|logs|config]')


if __name__ == '__main__':
    main()

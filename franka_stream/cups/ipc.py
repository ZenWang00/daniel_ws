"""Single-flight, asynchronous numeric snapshots between local containers.

The host creates a private session directory shared by these containers. JSON
is published only after its NPZ is complete. No pickle or network listener.
"""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import threading
import time
import traceback
import uuid

import numpy as np


class WorkerError(RuntimeError):
    pass


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + '.part-' + uuid.uuid4().hex)
    try:
        with tmp.open('w', encoding='utf-8') as stream:
            json.dump(value, stream, ensure_ascii=False, allow_nan=False)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _save_arrays(path, arrays):
    if any(np.asarray(a).dtype.kind not in 'biufc' for a in arrays.values()):
        raise ValueError('Worker arrays must be numeric, never Python objects')
    tmp = path.with_suffix('.part')
    try:
        with tmp.open('wb') as stream:
            np.savez(stream, **arrays)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _load_arrays(path):
    with np.load(path, allow_pickle=False) as archive:
        return {k: archive[k].copy() for k in archive.files}


class WorkerClient:
    def __init__(self, session, kind, timeout=120.):
        if kind not in ('vision', 'grasp'):
            raise ValueError('Unknown worker kind')
        self.directory = Path(session) / kind
        self.directory.mkdir(parents=True, exist_ok=True)
        self.timeout = timeout
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix=kind+'-ipc')
        self._stop = threading.Event()
        self._future = None
        self.job = None

    @property
    def busy(self):
        return self._future is not None

    def submit(self, op, payload=None, arrays=None):
        if self.busy:
            raise RuntimeError('Only one in-flight request per worker is allowed')
        if self._stop.is_set():
            raise RuntimeError('Worker client is closed')
        frozen = {k: np.array(a, copy=True) for k, a in (arrays or {}).items()}
        payload = json.loads(json.dumps(payload or {}, allow_nan=False))
        self.job = uuid.uuid4().hex
        self._future = self._pool.submit(self._exchange, self.job, op, payload, frozen)
        return self.job

    def _exchange(self, job, op, payload, arrays):
        request_data = self.directory / (job + '-in.npz')
        response_data = self.directory / (job + '-out.npz')
        try:
            _save_arrays(request_data, arrays)
            atomic_json(self.directory / 'request.json', dict(id=job, op=op, payload=payload))
            deadline = time.monotonic() + self.timeout
            while not self._stop.wait(.01):
                try:
                    response = json.loads((self.directory / 'response.json').read_text())
                except FileNotFoundError:
                    response = None
                if response is not None and response.get('id') == job:
                    if 'error' in response:
                        raise WorkerError(response['error'])
                    return dict(id=job, payload=response['payload'], arrays=_load_arrays(response_data))
                if time.monotonic() >= deadline:
                    raise WorkerError(f'{self.directory.name} worker timed out during {op}')
            raise WorkerError('Worker exchange cancelled')
        finally:
            request_data.unlink(missing_ok=True)
            response_data.unlink(missing_ok=True)

    def poll(self):
        if self._future is None or not self._future.done():
            return None
        future, self._future = self._future, None
        return future.result()

    def close(self):
        self._stop.set()
        self._pool.shutdown(wait=True, cancel_futures=True)


def serve(session, kind, handler):
    """Run handler(op, metadata, numeric_arrays) -> (metadata, numeric_arrays)."""
    directory = Path(session) / kind
    directory.mkdir(parents=True, exist_ok=True)
    last = None
    while not (Path(session) / 'stop').exists():
        try:
            request = json.loads((directory / 'request.json').read_text())
        except FileNotFoundError:
            time.sleep(.02)
            continue
        job = request.get('id', '')
        if len(job) != 32 or any(c not in '0123456789abcdef' for c in job):
            raise ValueError('Invalid worker request ID')
        if job == last:
            time.sleep(.02)
            continue
        last = job
        try:
            arrays = _load_arrays(directory / (job + '-in.npz'))
            payload, output = handler(request['op'], request['payload'], arrays)
            json.dumps(payload, allow_nan=False)
            _save_arrays(directory / (job + '-out.npz'), output)
            response = dict(id=job, payload=payload)
        except Exception as error:
            traceback.print_exc()
            response = dict(id=job, error=f'{type(error).__name__}: {error}')
        atomic_json(directory / 'response.json', response)

"""Bounded, serial IPC for one Legacy search on a CPU/CUDA worker (POSIX)."""
import math
import os
import selectors
import struct
import subprocess
import threading
import time


class Worker:
    def __init__(self, solver, timeout=120):
        if os.name != 'posix':
            raise ValueError('The persistent solver requires POSIX pipes')
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError('The worker timeout must be finite and positive')
        self.solver = os.path.realpath(solver)
        self.timeout = timeout
        self.process = None
        self.selector = None
        self.owner = (os.getpid(), threading.get_ident())
        self.requests = 0
        self.request_seconds = 0.0
        self.stderr = bytearray()
        self.buffer = bytearray()
        self.busy = False

    def __enter__(self):
        if self.process is not None:
            raise RuntimeError('The worker cannot be reopened')
        try:
            self.process = subprocess.Popen([self.solver, '--worker'], stdin=subprocess.PIPE,
                                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
            self.selector = selectors.DefaultSelector()
            for name in ('stdin', 'stdout', 'stderr'):
                os.set_blocking(getattr(self.process, name).fileno(), False)
            self.selector.register(self.process.stdout, selectors.EVENT_READ, 'stdout')
            self.selector.register(self.process.stderr, selectors.EVENT_READ, 'stderr')
            self._exchange(b'', b'READY QSB1', startup=True)
            return self
        except BaseException:
            self.close(abort=True)
            raise

    def _exchange(self, payload, end, startup=False):
        deadline = time.monotonic() + self.timeout
        pending, lines, size = memoryview(payload), [], 0
        if pending:
            self.selector.register(self.process.stdin, selectors.EVENT_WRITE, 'stdin')
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError('Persistent solver request timed out')
            for key, _ in self.selector.select(min(left, 0.2)):
                if key.data == 'stdin':
                    try:
                        pending = pending[os.write(key.fd, pending):]
                    except BlockingIOError:
                        continue
                    if not pending:
                        self.selector.unregister(key.fileobj)
                    continue
                try:
                    data = os.read(key.fd, 65536)
                except BlockingIOError:
                    continue
                if key.data == 'stderr':
                    self.stderr = (self.stderr + data)[-8192:]
                    if not data:
                        self.selector.unregister(key.fileobj)
                    continue
                if not data:
                    try:
                        self.stderr = (self.stderr + os.read(self.process.stderr.fileno(), 8192))[-8192:]
                    except OSError:
                        pass
                    detail = self.stderr[-2000:].decode('utf-8', errors='replace').strip()
                    raise RuntimeError('Persistent solver exited before completing its response: ' + detail)
                size += len(data)
                if size > 4 * 1024 * 1024:
                    raise RuntimeError('Persistent solver response exceeds the limit')
                self.buffer += data
                while b'\n' in self.buffer:
                    line, _, self.buffer = self.buffer.partition(b'\n')
                    if line == end:
                        if pending or self.buffer or (not startup and sum(x[0] == 'DONE' for x in lines) != 1):
                            raise RuntimeError('Incomplete or extra persistent solver response')
                        return lines
                    fields = line.decode('ascii').split()
                    if startup or not fields or fields[0] not in ('JOB', 'HIT', 'DONE'):
                        raise RuntimeError('Unexpected persistent solver response')
                    lines.append(fields)

    def run(self, args):
        if self.owner != (os.getpid(), threading.get_ident()) or self.busy:
            raise RuntimeError('A worker must be used serially by its creating thread')
        if self.process is None or self.process.poll() is not None or self.selector is None:
            raise RuntimeError('Persistent solver is closed')
        encoded = [os.fsencode(str(a)) for a in args]
        if not 0 < len(encoded) <= 288 or any(not a or len(a) > 4096 or b'\0' in a for a in encoded):
            raise ValueError('Invalid persistent solver arguments')
        if sum(map(len, encoded)) > 1 << 20:
            raise ValueError('Persistent solver request exceeds the limit')
        payload = struct.pack('<I', len(encoded)) + b''.join(struct.pack('<I', len(a)) + a for a in encoded)
        self.busy = True
        start = time.monotonic()
        try:
            self.requests += 1
            return self._exchange(payload, f'END {self.requests} 0'.encode('ascii'))
        except BaseException:
            self.close(abort=True)
            raise
        finally:
            self.request_seconds += time.monotonic() - start
            self.busy = False

    def close(self, abort=False):
        if self.selector is not None:
            self.selector.close()
            self.selector = None
        if self.process is None:
            return
        if self.process.poll() is None:
            if abort:
                self.process.kill()
            else:
                self.process.stdin.close()       # EOF between requests: release the CUDA context.
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=2)
        for stream in (self.process.stdin, self.process.stdout, self.process.stderr):
            stream.close()

    def __exit__(self, exc_type, exc, tb):
        self.close(abort=exc_type is not None)

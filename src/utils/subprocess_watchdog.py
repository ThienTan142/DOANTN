"""RAM guard for owned download children; never terminates training workers."""
from contextlib import contextmanager
import threading

import psutil


def _stop_owned_tree(child):
    if child.poll() is not None:
        return
    try:
        descendants = psutil.Process(child.pid).children(recursive=True)
    except psutil.NoSuchProcess:
        descendants = []
    for process in reversed(descendants):
        try:
            process.terminate()
        except psutil.NoSuchProcess:
            pass
    if child.poll() is None:
        child.terminate()


@contextmanager
def child_memory_guard(child, minimum_mib=None):
    failures = []
    if minimum_mib is None:
        yield failures
        return
    stop = threading.Event()

    def monitor():
        while not stop.wait(0.25):
            if child.poll() is not None:
                return
            try:
                available = psutil.virtual_memory().available/2**20
                if available < minimum_mib:
                    failures.append(f"RAM floor during download: {available:.1f}MiB available; need{minimum_mib}MiB")
                    _stop_owned_tree(child)
                    return
            except psutil.NoSuchProcess:
                return
            except Exception as error:
                failures.append(f"Download memory monitor failed: {type(error).__name__}")
                _stop_owned_tree(child)
                return

    thread = threading.Thread(target=monitor, name="owned-download-ram-guard", daemon=True)
    thread.start()
    try:
        yield failures
    finally:
        stop.set()
        thread.join(timeout=2)

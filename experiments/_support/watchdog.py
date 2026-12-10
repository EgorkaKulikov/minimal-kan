"""Independent subprocess deadline for public reproduction entry points."""
import os
import signal
import subprocess


def run_bounded(command, seconds, *, env=None, cwd=None):
    """Run once within the supplied remaining budget, killing and reaping on failure.

    POSIX workers run in their own session, so timeout/interruption stops their
    entire process group. On Windows the saved-data worker has no subprocesses;
    terminating and reaping that worker enforces its portable deadline.
    """
    if seconds <= 0:
        raise TimeoutError('No wall-clock budget remains')
    child = subprocess.Popen(command, env=env, cwd=cwd,
                             start_new_session=(os.name == 'posix'))

    def stop():
        if os.name == 'posix':
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        elif child.poll() is None:
            child.kill()
        child.wait()

    try:
        code = child.wait(timeout=seconds)
    except subprocess.TimeoutExpired as exc:
        stop()
        raise TimeoutError('Independent controller hard deadline exhausted') from exc
    except BaseException:
        stop()
        raise
    if code:
        # Also remove any remaining POSIX descendants of a failed worker.
        stop()
        raise subprocess.CalledProcessError(code, command)
    return code

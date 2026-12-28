"""Save the monitoring window as a video that plays in real time."""
from pathlib import Path
import sys
import threading
import time


FPS = 15


class ScreenRecording:
    """Write the newest picture at a fixed rate on its own thread.

    ``add`` only hands the picture over, so encoding never delays the control
    loop. While the window stands still, the last picture is repeated: a moment
    in the video is that many seconds after ``started_at``. An AVI stays
    playable when the program is killed before the file is closed.
    """

    def __init__(self, path):
        self.path = Path(path)
        self.started_at = None
        self.error = None
        self._image = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name='screen-recording', daemon=True)

    def add(self, image):
        """Hand over the newest picture; return whether it is the first one."""
        self._image = image
        first = self.started_at is None
        if first:
            self.started_at = time.monotonic()
            self._thread.start()
        return first

    def _run(self):
        try:
            self._write()
        except Exception as error:  # A lost video must never stop the robot program.
            self.error = f'{type(error).__name__}: {error}'
            print(f'Screen recording stopped: {self.error}', file=sys.stderr, flush=True)

    def _write(self):
        import cv2
        height, width = self._image.shape[:2]
        writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*'XVID'), FPS, (width, height))
        if not writer.isOpened():
            raise RuntimeError(f'cannot write {self.path}')
        written, stopping = 0, False
        try:
            while not stopping:
                stopping = self._stop.wait(max(0., self.started_at+written/FPS-time.monotonic()))
                writer.write(self._image)
                written += 1
        finally:
            writer.release()

    def close(self):
        self._stop.set()
        if self.started_at is not None:
            self._thread.join(timeout=5.)

"""Read mapped Xbox sticks and the left bumper through Linux joydev."""

import errno
import fcntl
import os
import struct


EVENT = struct.Struct("=IhBB")  # struct js_event in linux/joystick.h
BUTTON, AXIS, INIT = 0x01, 0x02, 0x80
ABS_X, ABS_Y, ABS_RY, BTN_TL = 0x00, 0x01, 0x04, 0x136


def _joystick_info(fd, number, size):
    # Linux _IOR('j', number, buffer) for the native x86/arm joydev ABI.
    request = (2 << 30) | (size << 16) | (ord("j") << 8) | number
    data = bytearray(size)
    fcntl.ioctl(fd, request, data)
    return data


class XboxPad:
    """Open as a context manager. read() returns base-frame sticks, LB, reset."""

    def __init__(self, device="/dev/input/js0"):
        self.device = device
        self.fd = None

    def __enter__(self):
        self.fd = os.open(self.device, os.O_RDONLY | os.O_NONBLOCK)
        try:
            self.name = _joystick_info(self.fd, 0x13, 128).partition(b"\0")[0].decode(
                errors="replace"
            )
            axis_count = _joystick_info(self.fd, 0x11, 1)[0]
            button_count = _joystick_info(self.fd, 0x12, 1)[0]
            # Fixed-size kernel maps, with only the first count entries active.
            axes = _joystick_info(self.fd, 0x32, 64)[:axis_count]
            buttons = memoryview(_joystick_info(self.fd, 0x34, 1024)).cast("H")
            try:
                self._stick_ids = tuple(axes.index(code) for code in (ABS_Y, ABS_X, ABS_RY))
                self._lb_id = buttons[:button_count].tolist().index(BTN_TL)
            except ValueError as exc:
                raise OSError(
                    errno.ENOTSUP, f"{self.name} lacks a required stick axis or LB", self.device
                ) from exc
            self._raw = {}
            self._held = None
            self._in_init = False
        except BaseException:
            os.close(self.fd)
            self.fd = None
            raise
        return self

    def __exit__(self, exc_type, exc, traceback):
        os.close(self.fd)
        self.fd = None

    def read(self):
        """Drain queued events. A release or resync latches reset for this call."""
        reset = False
        while True:
            try:
                data = os.read(self.fd, EVENT.size * 64)
            except BlockingIOError:
                break
            if not data:
                raise OSError(errno.ENODEV, "Controller disconnected", self.device)
            for _, value, event_type, number in EVENT.iter_unpack(data):
                init = bool(event_type & INIT)
                kind = event_type & ~INIT
                if init:
                    reset = True
                    # joydev starts each new snapshot at button zero after an overflow.
                    if not self._in_init or (kind == BUTTON and number == 0):
                        self._raw.clear()
                        self._held = None
                self._in_init = init
                if kind == AXIS and number in self._stick_ids:
                    if init or number in self._raw:
                        self._raw[number] = value
                elif kind == BUTTON and number == self._lb_id:
                    if init or self._held is not None:
                        self._held = bool(value)
                        if not self._held:
                            reset = True
        if self._held is None or len(self._raw) != 3:
            raise OSError(errno.EPROTO, "Incomplete initial controller state", self.device)
        sticks = tuple(-max(-1.0, self._raw[i] / 32767.0) for i in self._stick_ids)
        return sticks, self._held, reset

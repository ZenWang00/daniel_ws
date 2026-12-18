"""Xbox input for the original cup experiment: [right, forward], LB and A."""
import errno
import os

import numpy as np
from xbox_input import _joystick_info, EVENT, BUTTON, AXIS, INIT

ABS_X, ABS_Y, BTN_SOUTH, BTN_TL = 0x00, 0x01, 0x130, 0x136


class InputGate:
    def __init__(self):
        self.saw_lb_release = False
        self.a_released = False
        self.previous_a = None

    def update(self, raw, lb, a, *, reset=False, interrupted=False, edge=None):
        if reset:
            self.saw_lb_release = self.a_released = False
            self.previous_a = None
        pressed = self.previous_a is False and bool(a) if edge is None else edge
        self.previous_a = bool(a)
        if not lb or interrupted:
            self.saw_lb_release = True
        enabled = bool(lb and self.saw_lb_release and not reset and not interrupted)
        raw = np.asarray(raw, dtype=float)
        stick = np.sign(raw) * np.maximum(np.abs(raw)-.10, 0.)/.90
        accepted_a = bool(enabled and pressed and self.a_released)
        self.a_released = bool(enabled and not a)
        return dict(stick=stick if enabled else np.zeros(2), raw=raw, enabled=enabled,
                    a_pressed=accepted_a, lb=bool(lb), reset=bool(reset or interrupted))


class CupPad:
    def __init__(self, device='/dev/input/js0'):
        self.device = device
        self.fd = None
        self.gate = InputGate()

    def __enter__(self):
        self.fd = os.open(self.device, os.O_RDONLY | os.O_NONBLOCK)
        try:
            self.name = _joystick_info(self.fd, 0x13, 128).partition(b'\0')[0].decode(errors='replace')
            axes = _joystick_info(self.fd, 0x32, 64)[:_joystick_info(self.fd, 0x11, 1)[0]]
            buttons = memoryview(_joystick_info(self.fd, 0x34, 1024)).cast('H')
            buttons = buttons[:_joystick_info(self.fd, 0x12, 1)[0]].tolist()
            self._x, self._y = axes.index(ABS_X), axes.index(ABS_Y)
            self._a, self._lb = buttons.index(BTN_SOUTH), buttons.index(BTN_TL)
            self.axes, self.buttons = {}, {}
            self._in_init = False
        except BaseException:
            os.close(self.fd)
            self.fd = None
            raise
        return self

    def read(self):
        reset = interrupted = edge = False
        while True:
            try:
                data = os.read(self.fd, EVENT.size*64)
            except BlockingIOError:
                break
            if not data:
                raise OSError(errno.ENODEV, 'Xbox disconnected', self.device)
            for _, value, event_type, number in EVENT.iter_unpack(data):
                init, kind = bool(event_type & INIT), event_type & ~INIT
                if init:
                    reset = True
                    if not self._in_init or (kind == BUTTON and number == 0):
                        self.axes.clear()
                        self.buttons.clear()
                    self._in_init = True
                else:
                    self._in_init = False
                if kind == AXIS and number in (self._x, self._y):
                    if init or number in self.axes:
                        self.axes[number] = max(-1., value/32767.)
                elif kind == BUTTON and number in (self._a, self._lb):
                    previous = self.buttons.get(number)
                    if init or previous is not None:
                        self.buttons[number] = bool(value)
                        if number == self._lb and not value and not init:
                            interrupted = True
                        if number == self._a and previous is False and value and not init:
                            edge = True
        if len(self.axes) != 2 or len(self.buttons) != 2:
            raise OSError(errno.EPROTO, 'Incomplete Xbox axes/LB/A state', self.device)
        return self.gate.update([self.axes[self._x], -self.axes[self._y]],
                                self.buttons[self._lb], self.buttons[self._a],
                                reset=reset, interrupted=interrupted, edge=edge)

    def close(self):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None

    def __exit__(self, *args):
        self.close()

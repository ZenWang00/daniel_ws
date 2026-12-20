"""Direct input: center then move/A; B refreshes grasps; LB is telemetry only."""
import errno
import os

import numpy as np
from xbox_input import _joystick_info, EVENT, BUTTON, AXIS, INIT

ABS_X, ABS_Y, BTN_SOUTH, BTN_EAST, BTN_TL = 0x00, 0x01, 0x130, 0x131, 0x136


class InputGate:
    def __init__(self):
        self.centered = False
        self.a_released = False
        self.previous_a = None
        self.b_released = False
        self.previous_b = None

    def update(self, raw, lb, a, *, b=False, reset=False, edge=None, b_edge=None):
        if reset:
            self.centered = self.a_released = self.b_released = False
            self.previous_a = self.previous_b = None
        pressed = self.previous_a is False and bool(a) if edge is None else edge
        b_pressed = self.previous_b is False and bool(b) if b_edge is None else b_edge
        self.previous_a = bool(a)
        self.previous_b = bool(b)
        raw = np.asarray(raw, dtype=float)
        if raw.shape != (2,) or not np.isfinite(raw).all():
            raise ValueError('Expected two finite cup joystick axes')
        stick = np.sign(raw) * np.maximum(np.abs(raw)-.10, 0.)/.90
        # Candidate preparation and device resync must not arm a deflected stick.
        # Once centered, physical LB transitions have no control meaning.
        if not reset and not np.any(stick):
            self.centered = True
        enabled = bool(self.centered and not reset)
        accepted_a = bool(enabled and pressed and self.a_released)
        self.a_released = bool(enabled and not a)
        # B requests observation/planning only. It does not require a centered
        # stick, but like A must be released after startup/resync before use.
        accepted_b = bool(not reset and b_pressed and self.b_released)
        self.b_released = bool(not reset and not b)
        return dict(stick=stick if enabled else np.zeros(2), raw=raw, enabled=enabled,
                    a_pressed=accepted_a, b_pressed=accepted_b, b=bool(b),
                    lb=bool(lb), reset=bool(reset))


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
            self._a, self._b, self._lb = (buttons.index(code) for code in (BTN_SOUTH, BTN_EAST, BTN_TL))
            self.axes, self.buttons = {}, {}
            self._in_init = False
        except BaseException:
            os.close(self.fd)
            self.fd = None
            raise
        return self

    def read(self):
        reset = edge = b_edge = False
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
                elif kind == BUTTON and number in (self._a, self._b, self._lb):
                    previous = self.buttons.get(number)
                    if init or previous is not None:
                        self.buttons[number] = bool(value)
                        if number == self._a and previous is False and value and not init:
                            edge = True
                        if number == self._b and previous is False and value and not init:
                            b_edge = True
        if len(self.axes) != 2 or len(self.buttons) != 3:
            raise OSError(errno.EPROTO, 'Incomplete Xbox axes/LB/A/B state', self.device)
        return self.gate.update([self.axes[self._x], -self.axes[self._y]],
                                self.buttons[self._lb], self.buttons[self._a],
                                b=self.buttons[self._b], reset=reset, edge=edge, b_edge=b_edge)

    def close(self):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None

    def __exit__(self, *args):
        self.close()

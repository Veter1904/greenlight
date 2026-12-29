"""Two virtual gamepads that press A in turn: a wired Xbox controller and one made by Steam.

Usage: pads.py <seconds to wait before the wired one is connected> <seconds to run> (needs write access to /dev/uinput)
Both are in /sys/devices/virtual/input, as on a Steam Deck with the xbox-gip driver.
"""
import fcntl
import os
import struct
import sys
import time

EV_SYN, EV_KEY, EV_ABS = 0, 1, 3
SET_EVBIT, SET_KEYBIT, SET_ABSBIT = 0x40045564, 0x40045565, 0x40045567
DEV_CREATE = 0x5501
BUTTONS = [0x130, 0x131, 0x133, 0x134, 0x136, 0x137, 0x13A, 0x13B, 0x13C, 0x13D, 0x13E]
STICKS, TRIGGERS, HAT = [0, 1, 3, 4], [2, 5], [0x10, 0x11]


def make(name, vendor, product):
    fd = os.open('/dev/uinput', os.O_WRONLY)
    fcntl.ioctl(fd, SET_EVBIT, EV_KEY)
    fcntl.ioctl(fd, SET_EVBIT, EV_ABS)
    for button in BUTTONS:
        fcntl.ioctl(fd, SET_KEYBIT, button)
    low, high = [0] * 64, [0] * 64
    for axis in STICKS + TRIGGERS + HAT:
        fcntl.ioctl(fd, SET_ABSBIT, axis)
        low[axis], high[axis] = (-32768, 32767) if axis in STICKS else (0, 255) if axis in TRIGGERS else (-1, 1)
    os.write(fd, struct.pack('80s4HI256i', name, 3, vendor, product, 0x110, 0, *high, *low, *([0] * 128)))
    fcntl.ioctl(fd, DEV_CREATE)
    return fd


def press(fd, value):
    for kind, code, number in ((EV_KEY, BUTTONS[0], value), (EV_SYN, 0, 0)):
        os.write(fd, struct.pack('llHHi', 0, 0, kind, code, number))


wait, run = float(sys.argv[1]), float(sys.argv[2])
wired = None
if wait == 0:
    wired = make(b'Xbox Wireless Controller', 0x045E, 0x0B12)
    time.sleep(0.5)
steam = make(b'Microsoft X-Box 360 pad 0', 0x28DE, 0x11FF)
start = time.monotonic()
print('PADS', flush=True)

while time.monotonic() - start < run:
    if wired is None and time.monotonic() - start >= wait:
        wired = make(b'Xbox Wireless Controller', 0x045E, 0x0B12)
        time.sleep(0.5)
    for pad in (wired, steam):
        if pad is not None:
            press(pad, 1)
            time.sleep(0.15)
            press(pad, 0)
            time.sleep(0.15)

"""Offline coverage of host joydev discovery and explicit device selection."""

import importlib.util
from pathlib import Path
import struct
import tempfile
import unittest


SPEC = importlib.util.spec_from_file_location(
    'daniel_station_gamepad_tests', Path(__file__).resolve().parents[1] / 'station.py'
)
station = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(station)


class InputBitmapTests(unittest.TestCase):
    def test_64_bit_words_preserve_unpadded_zero_words(self):
        value = '  40000000000000 0 0 0 2\n'
        self.assertEqual(station.decode_input_bitmap(value, 64), (1 << 310) | 2)

    def test_32_bit_words_address_the_same_left_bumper_bit(self):
        value = '400000 0 0 0 0 0 0 0 0 2'
        self.assertEqual(station.decode_input_bitmap(value, 32), (1 << 310) | 2)

    def test_default_word_width_matches_the_reader_abi(self):
        self.assertEqual(
            station.decode_input_bitmap('1 0'), 1 << (struct.calcsize('L') * 8)
        )
        self.assertEqual(station.decode_input_bitmap('0'), 0)

    def test_invalid_or_oversized_words_are_rejected(self):
        cases = [('', 64), (' \n', 64), ('not-hex', 64), ('1 nope', 64),
                 ('-1', 64), ('100000000', 32), ('10000000000000000', 64)]
        for value, width in cases:
            with self.subTest(value=value, width=width), self.assertRaises(ValueError):
                station.decode_input_bitmap(value, width)


class GamepadDiscoveryTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.sysroot = Path(temporary.name)

    def fixture(self, number, name='Xbox Wireless Controller', abs_bits='13', key_bits=None):
        device = self.sysroot / f'js{number}' / 'device'
        capabilities = device / 'capabilities'
        capabilities.mkdir(parents=True)
        (device / 'name').write_text(name + '\n')
        (capabilities / 'abs').write_text(abs_bits + '\n')
        if key_bits is None:
            key_bits = ('40000000000000 0 0 0 0' if struct.calcsize('L') == 8
                        else '400000 0 0 0 0 0 0 0 0 0')
        (capabilities / 'key').write_text(key_bits + '\n')
        return device

    def discover(self):
        return station.discover_gamepads(self.sysroot)

    def test_keyboard_js0_does_not_hide_controller_js1(self):
        self.fixture(0, 'LiteOn Lenovo Calliope USB Keyboard Gen3 Consumer Control',
                     abs_bits='3', key_bits='0')
        self.fixture(1)
        found = self.discover()
        by_device = {pad['device']: pad for pad in found}
        self.assertEqual(set(by_device), {'/dev/input/js0', '/dev/input/js1'})
        self.assertFalse(by_device['/dev/input/js0']['compatible'])
        self.assertTrue(by_device['/dev/input/js0']['detail'])
        self.assertTrue(by_device['/dev/input/js1']['compatible'])
        self.assertEqual(station.select_gamepad('auto', found)['device'], '/dev/input/js1')

    def test_capabilities_not_the_name_determine_eligibility(self):
        self.fixture(3, 'Generic wired controller')
        self.fixture(4, 'Xbox Wireless Controller', key_bits='0')
        found = self.discover()
        self.assertEqual(station.select_gamepad('auto', found)['device'], '/dev/input/js3')
        self.assertFalse(next(p for p in found if p['device'] == '/dev/input/js4')['compatible'])

    def test_missing_or_malformed_capabilities_are_not_eligible(self):
        missing = self.fixture(0)
        (missing / 'capabilities' / 'key').unlink()
        self.fixture(1, abs_bits='broken')
        self.fixture(2, key_bits='broken')
        found = self.discover()
        self.assertEqual(len(found), 3)
        for pad in found:
            with self.subTest(device=pad['device']):
                self.assertFalse(pad['compatible'])
                self.assertTrue(pad['detail'])
        with self.assertRaises(ValueError):
            station.select_gamepad('auto', found)

    def test_no_joydev_device_is_an_actionable_selection_error(self):
        self.assertEqual(self.discover(), [])
        with self.assertRaises(ValueError) as error:
            station.select_gamepad('auto', [])
        self.assertTrue(str(error.exception))

    def test_multiple_eligible_devices_require_an_explicit_selection(self):
        self.fixture(1, 'First controller')
        self.fixture(2, 'Second controller')
        found = self.discover()
        with self.assertRaises(ValueError) as error:
            station.select_gamepad('auto', found)
        for path in ('/dev/input/js1', '/dev/input/js2'):
            self.assertIn(path, str(error.exception))
        self.assertEqual(station.select_gamepad('/dev/input/js2', found)['name'],
                         'Second controller')

    def test_explicit_old_js0_keyboard_is_rejected_instead_of_remapped(self):
        self.fixture(0, 'Keyboard consumer control', abs_bits='0', key_bits='0')
        self.fixture(1)
        with self.assertRaises(ValueError) as error:
            station.select_gamepad('/dev/input/js0', self.discover())
        message = str(error.exception)
        self.assertIn('Keyboard consumer control', message)
        self.assertIn('/dev/input/js1', message)
        self.assertIn('DANIEL_XBOX_DEVICE=auto', message)

    def test_missing_explicit_device_reports_available_candidates(self):
        self.fixture(1)
        with self.assertRaises(ValueError) as error:
            station.select_gamepad('/dev/input/js9', self.discover())
        self.assertIn('/dev/input/js1', str(error.exception))
        self.assertIn('DANIEL_XBOX_DEVICE=auto', str(error.exception))

    def test_explicit_by_id_style_symlink_selects_its_resolved_joydev(self):
        self.fixture(1)
        alias = self.sysroot / 'usb-controller-joystick'
        alias.symlink_to('/dev/input/js1')
        self.assertEqual(station.select_gamepad(str(alias), self.discover())['device'],
                         '/dev/input/js1')

    def test_rediscovery_handles_changed_joydev_numbers(self):
        self.fixture(0, 'Keyboard consumer control', abs_bits='0', key_bits='0')
        self.fixture(1)
        self.assertEqual(station.select_gamepad('auto', self.discover())['device'],
                         '/dev/input/js1')
        (self.sysroot / 'js1').rename(self.sysroot / 'js7')
        self.assertEqual(station.select_gamepad('auto', self.discover())['device'],
                         '/dev/input/js7')


if __name__ == '__main__':
    unittest.main()

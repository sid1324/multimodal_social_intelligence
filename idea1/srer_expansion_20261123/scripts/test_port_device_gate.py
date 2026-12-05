"""CPU-only contract tests; these are not GPU/native acceptance evidence."""
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'runtime_port/src'))
from grounded_norm_sft.runtime.model import check_device
from grounded_norm_sft.runtime.errors import RuntimeContractError


class DeviceGateTests(unittest.TestCase):
    def fake_torch(self, memory=80_000_000_000):
        return SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True,
            device_count=lambda: 1,
            get_device_properties=lambda _: SimpleNamespace(name='test-device', total_memory=memory),
            get_device_capability=lambda _: (8, 0)), __version__='test',
            version=SimpleNamespace(cuda='test'),
            backends=SimpleNamespace(cudnn=SimpleNamespace(version=lambda: 0)))

    def test_unsealed_inventory_refused(self):
        with patch.dict(sys.modules, {'torch': self.fake_torch()}), patch(
                'grounded_norm_sft.runtime.pins.load_pins', return_value=({}, 'hash')):
            with self.assertRaises(RuntimeContractError):
                check_device()

    def test_exact_hardware_match_required(self):
        pins = {'srer_port_device': {'inventory_passed': True, 'name': 'test-device',
                'total_memory': 80_000_000_000, 'capability': [8, 0]}}
        with patch('grounded_norm_sft.runtime.pins.load_pins', return_value=(pins, 'hash')):
            with patch.dict(sys.modules, {'torch': self.fake_torch()}):
                self.assertEqual(check_device()['name'], 'test-device')
            with patch.dict(sys.modules, {'torch': self.fake_torch(40_000_000_000)}):
                with self.assertRaises(RuntimeContractError):
                    check_device()


if __name__ == '__main__':
    unittest.main()

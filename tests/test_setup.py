"""Launcher preflight must validate the environment instead of trusting a marker."""
from importlib.metadata import PackageNotFoundError

import pytest
import setup_check


@pytest.fixture
def pins(tmp_path):
    path = tmp_path / 'requirements.txt'
    path.write_text('# pinned\nalpha==1.0\nbeta==2.0+local\n', encoding='utf-8')
    return path


def test_stale_marker_does_not_hide_missing_package(pins, tmp_path):
    marker = tmp_path / 'privacy-setup-complete'
    marker.write_text('Verified dependency setup complete', encoding='utf-8')
    def version(name):
        if name == 'beta':
            raise PackageNotFoundError(name)
        return '1.0'
    assert setup_check.check(pins, marker, version=version, pip_check=lambda: True) == 1
    assert not marker.exists()


def test_healthy_environment_migrates_marker_without_install(pins, tmp_path):
    marker = tmp_path / 'privacy-setup-complete'
    marker.write_bytes(b'legacy or damaged receipt: ' + bytes([255]))
    version = {'alpha': '1.0', 'beta': '2.0+local'}.__getitem__
    assert setup_check.check(pins, marker, version=version, pip_check=lambda: True) == 0
    assert marker.read_text(encoding='utf-8').startswith('sha256:')
    before = marker.stat().st_mtime_ns
    assert setup_check.check(pins, marker, version=version, pip_check=lambda: True) == 0
    assert marker.stat().st_mtime_ns == before


def test_wrong_version_or_broken_dependency_invalidates_marker(pins, tmp_path):
    marker = tmp_path / 'privacy-setup-complete'
    version = {'alpha': '1.0', 'beta': '2.0+local'}.__getitem__
    assert setup_check.check(pins, marker, version=version, pip_check=lambda: True) == 0
    assert setup_check.check(pins, marker, version=lambda n: '0.0', pip_check=lambda: True) == 1
    assert not marker.exists()
    assert setup_check.check(pins, marker, version=version, pip_check=lambda: False) == 1
    assert not marker.exists()


def test_invalid_requirements_fail_closed(pins, tmp_path):
    pins.write_text('alpha>=1.0\n', encoding='utf-8')
    marker = tmp_path / 'privacy-setup-complete'
    with pytest.raises(ValueError, match='exact'):
        setup_check.check(pins, marker, version=lambda n: '1.0', pip_check=lambda: True)
    assert not marker.exists()



def test_receipt_fingerprint_changes_with_lock(pins, tmp_path):
    marker = tmp_path / 'privacy-setup-complete'
    version = {'alpha': '1.0', 'beta': '2.0+local'}.__getitem__
    assert setup_check.check(pins, marker, version=version, pip_check=lambda: True) == 0
    before = marker.read_bytes()
    pins.write_bytes(pins.read_bytes() + b'# updated lock comment' + bytes([10]))
    assert setup_check.check(pins, marker, version=version, pip_check=lambda: True) == 0
    assert marker.read_bytes() != before

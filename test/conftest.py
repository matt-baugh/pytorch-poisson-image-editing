import pytest
import torch


def pytest_configure(config):
    config.addinivalue_line('markers', 'gpu: test needs a CUDA device; skipped automatically when none is available')


def pytest_collection_modifyitems(config, items):
    if torch.cuda.is_available():
        return
    skip_gpu = pytest.mark.skip(reason='needs CUDA')
    for item in items:
        if 'gpu' in item.keywords:
            item.add_marker(skip_gpu)

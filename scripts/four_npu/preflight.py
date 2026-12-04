"""Reuse the established numeric NPU probe, extending its device loop to four."""
import importlib.metadata
import inspect
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
import npu_smoke_test


def main():
    out = Path(sys.argv[1])
    text = inspect.getsource(npu_smoke_test.compute)
    assert 'torch.npu.device_count() == 2' in text
    assert 'for index in range(2):' in text
    text = text.replace('torch.npu.device_count() == 2', 'torch.npu.device_count() == 4')
    text = text.replace('for index in range(2):', 'for index in range(4):')
    scope = dict(vars(npu_smoke_test))
    exec(compile(text, str(ROOT / 'scripts/npu_smoke_test.py'), 'exec'), scope)
    scope['compute'](out)
    result = dict(passed=True, device_count=4, physical_ids=[1, 2, 3, 4],
                  logical_ids=[0, 1, 2, 3],
                  software={name: importlib.metadata.version(name) for name in
                            ['torch', 'torch-npu', 'vllm', 'vllm-ascend', 'tokenizers']},
                  memory_limit_bytes=int(Path('/sys/fs/cgroup/memory.max').read_text()),
                  cpu_max=Path('/sys/fs/cgroup/cpu.max').read_text().strip(),
                  scope='FP16/BF16 matmul and FP16 attention; no model inference')
    (out / 'preflight.json').write_text(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()

"""Read and validate existing local safetensor shards; no network or downloads."""
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]


def main():
    out = Path(sys.argv[1])
    cfg = json.loads((ROOT / 'configs/four_npu/experiment.json').read_text())
    model = ROOT / cfg['model']
    config = json.loads((model / 'config.json').read_text())
    index = json.loads((model / 'model.safetensors.index.json').read_text())
    tensors = {}
    shards = []
    tensor_bytes = 0
    for name in sorted(set(index['weight_map'].values())):
        path = model / name
        with path.open('rb') as f:
            length = int.from_bytes(f.read(8), 'little')
            header = json.loads(f.read(length))
        max_end = 0
        for key, value in header.items():
            if key == '__metadata__':
                continue
            assert key not in tensors and index['weight_map'][key] == name
            begin, end = value['data_offsets']
            assert 0 <= begin <= end
            tensor_bytes += end - begin
            max_end = max(max_end, end)
            tensors[key] = value
        assert path.stat().st_size == 8 + length + max_end, ('truncated shard', name)
        shards.append(dict(file=name, bytes=path.stat().st_size,
                           header_sha256=hashlib.sha256(json.dumps(header, sort_keys=True).encode()).hexdigest()))
    assert set(tensors) == set(index['weight_map'])
    assert tensor_bytes == index['metadata']['total_size']
    assert {v['dtype'] for v in tensors.values()} == {'BF16'}
    files = {name: dict(bytes=(model / name).stat().st_size,
                        sha256=hashlib.sha256((model / name).read_bytes()).hexdigest())
             for name in ['config.json', 'tokenizer.json', 'tokenizer_config.json',
                          'generation_config.json', 'model.safetensors.index.json']}
    result = dict(passed=True, model=str(model), model_identity=cfg['model_identity'],
                  revision=cfg['model_revision'], local_only=True, downloaded=False,
                  tensor_count=len(tensors), tensor_bytes=tensor_bytes, shards=shards,
                  config=config, files=files,
                  scope='index/header/dtype/data-offset/file-size integrity; no whole-shard digest claim')
    target = out / 'model_integrity.json'
    if target.exists():
        assert json.loads(target.read_text()) == result, 'local model changed; use a new result root'
    else:
        with target.open('x') as f:
            json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()

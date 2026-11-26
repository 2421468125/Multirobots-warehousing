"""Extract just actor tensors from the four trusted upstream archives shipped with SEAC.

These are legacy torch.save files with module persistent IDs (not supported by
weights_only=True); match pinned Git blobs before reading, and only deserialize
known data types. Never use as a general checkpoint converter.
"""
import argparse
import collections
import hashlib
import pickle
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'upstream/seac/seac/pretrained/rware-small-4ag'


DIGESTS = (
    '336585e87459d6eff3f7bbc327a85d475500e800b8d34271c5e7aa4017542429',
    '14c548b421da019c9d0b93f0ef4d9771245cf1f09ffca5562c968a68c66a41ba',
    'b16e4e1a63825c82d98a3e67ff4c16430e4c5f0e482c59b45fb10bf0621fc54f',
    '1f0caebd7e5c5708e5bf3a12373e96be9e619332a7f8be871d4d7d0303ed4ebf',
)


class Holder:
    dump_patches = False


class LegacyReader(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in {('model', 'Policy'), ('model', 'MLPBase'), ('model', 'FCNetwork'),
                              ('distributions', 'Categorical'), ('torch.optim.adam', 'Adam'),
                              ('torch.nn.modules.container', 'Sequential'), ('torch.nn.modules.linear', 'Linear'),
                              ('torch.nn.modules.activation', 'ReLU')}:
            return Holder
        return {('collections', 'OrderedDict'): collections.OrderedDict,
                ('collections', 'defaultdict'): collections.defaultdict,
                ('__builtin__', 'dict'): dict, ('builtins', 'dict'): dict,
                ('torch._utils', '_rebuild_parameter'): torch._utils._rebuild_parameter,
                ('torch._utils', '_rebuild_tensor_v2'): torch._utils._rebuild_tensor_v2,
                ('torch', 'FloatStorage'): torch.FloatStorage}[module, name]


def read_actor(index, digest):
    p = SOURCE / f'agent{index}/models.pt'
    if hashlib.sha256(p.read_bytes()).hexdigest() != digest:
        raise ValueError(f'Unexpected upstream checkpoint contents: {p}')
    # Verify source identity first. Do not import old model or optimizer implementations.
    module = SimpleNamespace(__name__='legacy_actor_reader', Unpickler=LegacyReader, load=pickle.load)
    with p.open('rb') as f:
        # torch also uses pickle_module.load for the legacy headers, not only its Unpickler.
        module.load = lambda stream, **kw: LegacyReader(stream, **kw).load()
        obj = torch.load(f, pickle_module=module, map_location='cpu', weights_only=False)
    def walk(m, prefix=''):
        for name, value in vars(m).get('_parameters', {}).items():
            if value is not None:
                yield prefix + name, value.detach().cpu()
        for name, child in vars(m).get('_modules', {}).items():
            yield from walk(child, prefix + name + '.')
    params = dict(walk(obj['model']))
    return {f'{idx}.{kind}': params[f'{layer}.{kind}']
            for idx, layer in [('0', 'base.actor.0'), ('2', 'base.actor.2'), ('4', 'dist.linear')]
            for kind in ('weight', 'bias')}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / 'runs/author-small/policy.pt')
    args = parser.parse_args()
    actors = [read_actor(i, digest) for i, digest in enumerate(DIGESTS)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('xb') as f:
        torch.save({'agents': actors, 'env_id': 'rware-small-4ag-v1', 'activation': 'relu',
                    'method': 'author-released-seac', 'steps': None, 'seed': None,
                    'sha256': list(DIGESTS)}, f)
    print(args.out)

"""Pinned upstream sources and downloadable assets used by the retained models."""
from pathlib import Path
from Part1.Tools.configs.paths import PROJECT

# One declaration per weight; runtime receipts are outputs, not configuration inputs.
_WEIGHTS = (
    ('facebook/VGGT-1B', '860abec7937da0a4c03c41d3c269c366e82abdf9', 'model.safetensors', 'Pretrained/VGGT-1B/model.safetensors', 5026367224, 'f164acf60724910d8fe1578bb499d800850c7bb0948db7555c413f9fbe60467e'),
    ('facebook/VGGT-Omega', 'main', 'vggt_omega_1b_416_reproduce.pt', 'Pretrained/VGGT-Omega/vggt_omega_1b_416_reproduce.pt', 4576703488, 'e900833330eb0e570e10543e6108d0dd704fa7c8dbc32738a645987875298896'),
    ('torchvision/VGG16', '397923af', 'vgg16-397923af.pth', 'Pretrained/torch/hub/checkpoints/vgg16-397923af.pth', 553433881, '397923af8e79cdbb6a7127f12361acd7a2f83e06b05044ddf496e83de57a5bf0'),
    ('depth-anything/DA3-GIANT-1.1', '72ee9f89ce4e50d704e9d55ee9c646ec8dc25a19', 'config.json', 'Pretrained/DA3-GIANT-1.1/config.json', 1880, '74626a50d6dee2a11820291a4305c1a34aa5adc4f7260908bbdbc9a939ba8e93'),
    ('depth-anything/DA3-GIANT-1.1', '72ee9f89ce4e50d704e9d55ee9c646ec8dc25a19', 'model.safetensors', 'Pretrained/DA3-GIANT-1.1/model.safetensors', 5422814644, '1e47a08338ca73a6d6a21d37fd060b26b993b672bc6ddf6295fe474df2592001'),
)

def pretrained_assets():
    values=[]
    for repo,revision,name,path,size,checksum in _WEIGHTS:
        url=('https://download.pytorch.org/models/'+name if repo=='torchvision/VGG16' else
             f'https://huggingface.co/{repo}/resolve/{revision}/{name}')
        values.append(dict(repo=repo,revision=revision,file=name,path=path,size_bytes=size,sha256=checksum,url=url))
    return values

def weight(repo, filename):
    return next(a for a in pretrained_assets() if a['repo']==repo and a['file']==filename)

RELEASE_REPOSITORY = "KTfine/ICV_P4"
RELEASE_TAG = "part1-main3k-checkpoints-v1"
_RELEASE_FILES = (
    ('part1-3k-dl3dv-2.zip', 199961166, 'sha256:1f91a812dcbec574d2f0812b68e3d8b679946d4aeab49f6eece4ec98cacf066b'),
    ('part1-3k-re10k-1.zip', 231253943, 'sha256:a8cd9ac47d535bb1e3c7286b57f01cb5b13a667ef52f592acfe080404aa2fd2a'),
    ('part1-3k-waymo-405841.zip', 152678756, 'sha256:547d5738dd173ee0ccb5dfc5cadbdb28d11fe8db941b3c3ce6cc36c8894d296c'),
    ('SHA256SUMS.txt', 266, 'sha256:c9eaac8eda843dbf5ed2828e66982c47b78d7f698910a149369ba44a666400b0'),
)

def release_spec():
    return {'repository':RELEASE_REPOSITORY,'tag':RELEASE_TAG,
            'url':f'https://github.com/{RELEASE_REPOSITORY}/releases/tag/{RELEASE_TAG}',
            'assets':[{'name':n,'size':s,'digest':h} for n,s,h in _RELEASE_FILES]}

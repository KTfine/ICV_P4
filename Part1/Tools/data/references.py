"""Native camera references and deterministic experiment-specific adapters.

Data owns two camera files per scene. Protocols and historical audit identities
live with the code; derived scoring/manifests are disposable experiment assets.
"""
from pathlib import Path
import hashlib
import json

from Part1.Tools.data.layout import DATA, DERIVED


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def camera_path(scene, representation='original'):
    if representation not in ('original', 'prepared'):
        raise ValueError('Unknown camera representation.')
    return DATA / scene / f'reference_{representation}.json'


def read_cameras(scene, representation='original'):
    """Read camera values as stored; never reapply the Waymo pose correction."""
    path = camera_path(scene, representation)
    value = json.loads(path.read_text())
    if value['dataset'] != scene or value['camera_convention'] != 'opencv_c2w':
        raise ValueError('Reference dataset/convention mismatch.')
    if scene == 'waymo-405841' and value['pose_status'] != 'fixed_waymo_camera_correction_already_applied':
        raise ValueError('Waymo must store the already corrected camera poses.')
    frames = {f['image_id']: f for f in value['frames']}
    if len(frames) != len(value['frames']):
        raise ValueError('Duplicate camera IDs.')
    return value, frames


def write_derived(path, content):
    """Refresh a reproducible adapter without modifying its authoritative inputs."""
    path = Path(path)
    if path.exists() and path.read_bytes() == content:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    import os
    import tempfile
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(content)
    os.replace(temporary, path)
    return path


def scoring_value(scene):
    """Derive scoring intrinsics and protocol metadata from native Data references."""
    import numpy as np
    from Part1.Tools.data.protocol import selection
    original,_=read_cameras(scene)
    split=selection(scene)
    first=original['frames'][0]
    scale=min(1.0,640/max(first['width'],first['height']))
    width,height=max(1,round(first['width']*scale)),max(1,round(first['height']*scale))
    transform={'undistort':scene=='waymo-405841','resize':[width,height],'crop':None,'resample':'lanczos'}
    frames=[]
    for frame in original['frames']:
        sx,sy=width/frame['width'],height/frame['height']
        affine=np.array([[sx,0,(sx-1)/2],[0,sy,(sy-1)/2],[0,0,1.]])
        frames.append({'image_id':frame['image_id'],'c2w':frame['c2w'],
                       'K':(affine@np.asarray(frame['K'])).tolist(),'width':width,'height':height})
    value={'dataset':scene,'camera_convention':'opencv_c2w','pose_convention_verified':True,
           'reference_kind':original['reference_kind'],'units':original['units'],'source':original['source'],
           'pose_status':original['pose_status'],'reference_transform':transform,
           'verification':{'full_train_ids':split['full_train_ids'],'partition_sha256':split['partition_sha256'],'seed':42},
           'frames':frames}
    return value,(json.dumps(value,indent=2,allow_nan=False)+'\n').encode()


def scoring_reference(scene):
    _, content = scoring_value(scene)
    return write_derived(DERIVED / scene / 'scoring_reference.json', content)


def validate_scoring_reference(value, scene):
    """Validate old or new paths against the same native camera authority."""
    expected, _ = scoring_value(scene)
    if value != expected:
        raise ValueError(f'Scoring camera values/provenance changed: {scene}')


def prepared_manifest_path(scene):
    return DERIVED / scene / 'scene.json'


def prepared_manifest(scene):
    """Build a transient Part 1 adapter from actual images and native cameras."""
    from Part1.Tools.data.protocol import inventory
    from Part1.Tools.data.splits import image_integrity
    records,rule,group_audit=inventory(scene)
    original,originals=read_cameras(scene)
    prepared,cameras=read_cameras(scene,'prepared')
    if set(cameras)!={Path(f['name']).stem for f in records} or cameras.keys()!=originals.keys():
        raise ValueError('Image and reference-camera inventories differ.')
    first=next(iter(cameras.values()))
    value={'schema_version':2,'scene':scene,'width':first['width'],'height':first['height'],
           'coordinate_system':'opencv_c2w','pixel_coordinate_convention':'opencv_integer_centers',
           'split_protocol':rule,'split_counts':group_audit['split_counts'],'excluded_count':group_audit['excluded_count'],
           'reference_provenance':{k:prepared[k] for k in ('source','units','pose_status')},'frames':[]}
    partitions={'train':'Train','val':'Validation','test':'Test'}
    for record in records:
        name=Path(record['name']).stem;camera=cameras[name]
        if camera['c2w']!=originals[name]['c2w']:raise ValueError('Original/Prepared poses differ.')
        source=DATA/scene/'Original'/record['name']
        target=(DATA/scene/'Prepared'/partitions[record['split']]/record['name'] if record['split'] in partitions else source)
        processed=image_integrity(target)
        value['frames'].append({**record,**processed,'source_sha256':record['image_sha256'],
             'source_pixel_sha256':record['image_pixel_sha256'],'K':camera['K'],'K_ref':camera['K'],
             'c2w':camera['c2w'],'c2w_ref':camera['c2w'],'image_path':str(target),'source_path':str(source)})
    value['K_ref']=first['K']
    return value


def export_prepared_manifest(scene):
    value = prepared_manifest(scene)
    content = (json.dumps(value, indent=2, allow_nan=False) + '\n').encode()
    return write_derived(prepared_manifest_path(scene), content)

import hashlib
import io
from pathlib import Path
from zipfile import ZipFile

import requests
import prep_shanghai


if __name__ == '__main__':
    response = requests.get('https://ndownloader.figshare.com/files/42966622',timeout=60)
    response.raise_for_status()
    digest = hashlib.sha256(response.content).hexdigest()
    assert digest == '59b5f5c4053a32bb6b7827844a0191597dc82228fe88ce332a189fdfc659c4cb'
    with ZipFile(io.BytesIO(response.content)) as archive:
        for name in archive.namelist():
            parts = Path(name).parts
            if '__MACOSX' in parts or not name.endswith(('.xls','.xlsx')):
                continue
            if 'Shanghai_T2DM' in parts:
                relative = Path(*parts[parts.index('Shanghai_T2DM'):])
            elif Path(name).name.startswith('Shanghai_T2DM_Summary'):
                relative = Path(name).name
            else:
                continue
            dest = prep_shanghai.RAW / relative
            assert dest.resolve().is_relative_to(prep_shanghai.RAW.resolve())
            dest.parent.mkdir(exist_ok=True,parents=True)
            dest.write_bytes(archive.read(name))
    prep_shanghai.main('t2dm')

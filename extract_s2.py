"""Extract only complete pilot files from the official Linux multivolume TARs."""

import argparse
import hashlib
import json
import shutil
import tarfile
import zipfile
from pathlib import Path

NAMES = {
    "S2/Image_Data/Walking_1_(C1).avi",
    "S2/Mocap_Data/Walking_1.c3d",
    "S2/Mocap_Data/Static.c3d",
    "S2/Mocap_Data/Walking_1.mat",
    "S2/Mocap_Data/Static.mat",
    "S2/Mocap_Data/S2.mp",
    *(f"S2/Calibration_Data/C{i}.cal" for i in range(1, 4)),
}
CAMERAS = ["C1", "C2", "C3", "BW1", "BW2", "BW3", "BW4"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("downloads", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    root = args.out
    root.mkdir(parents=True, exist_ok=True)
    provenance = {}

    def write(rel, archive, stream):
        dest = root / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".partial")
        with tmp.open("wb") as file:
            shutil.copyfileobj(stream, file, 1024 * 1024)
        with tmp.open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        if dest.exists():
            with dest.open("rb") as file:
                if hashlib.file_digest(file, "sha256").hexdigest() != digest:
                    raise ValueError(f"Conflicting source for {rel}")
            tmp.unlink()
        else:
            tmp.rename(dest)
        provenance[rel] = {"archive": archive.name, "sha256": digest, "bytes": dest.stat().st_size}
        print(archive.name, rel, digest)

    ofs = args.downloads / "Critical_Update_OFS_files.zip"
    with zipfile.ZipFile(ofs) as z:
        for cam in CAMERAS:
            rel = f"S2/Sync_Data/Walking_1_({cam}).ofs"
            (name,) = [n for n in z.namelist() if n.endswith("/" + rel)]
            with z.open(name) as stream:
                write(rel, ofs, stream)

    for path in sorted(args.downloads.glob("HumanEvaI_Data_CD*.tar")):
        size = path.stat().st_size
        with tarfile.open(path, "r:") as tar:
            for item in tar:
                # GNU type M is the remainder of a member split across volumes.
                # Never treat it or a trailing fragment as a full file.
                if item.offset_data + item.size > size:
                    break
                if item.type != tarfile.REGTYPE or item.name not in NAMES:
                    continue
                with tar.extractfile(item) as stream:
                    write(item.name, path, stream)
    (root / "sources.json").write_text(json.dumps(provenance, indent=2) + "\n")
    missing = NAMES - provenance.keys()
    if missing:
        raise SystemExit("Still required: " + ", ".join(sorted(missing)))


if __name__ == "__main__":
    main()

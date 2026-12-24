import argparse
import io
import os
import shutil
import stat
import sys
import tempfile
import urllib.request
import zipfile


def download_ribasim(version: str, output_dir: str) -> None:
    tempdir = tempfile.mkdtemp()

    platform = "windows" if sys.platform == "win32" else "linux"
    url = f"https://github.com/Deltares/Ribasim/releases/download/v{version}/ribasim_{platform}.zip"
    archive = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(url).read()))
    archive.extractall(tempdir)
    # zipfile writes symbolic links as text files, restore them
    for info in archive.infolist():
        if stat.S_ISLNK(info.external_attr >> 16):
            link = os.path.join(tempdir, info.filename)
            os.remove(link)
            os.symlink(archive.read(info).decode(), link)
    shutil.move(tempdir + "/ribasim", output_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download Ribasim binaries.")
    parser.add_argument("version", help="Ribasim version to download (e.g. 2025.6.0)")
    parser.add_argument("output_dir", help="Directory to place the downloaded binaries")
    args = parser.parse_args()
    download_ribasim(args.version, args.output_dir)

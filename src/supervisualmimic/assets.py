"""Fetch the files the repository needs but does not hold: the clips, and what
the PHP baselines read.

  svm download                 the clips (about 340 MB)
  svm download php-student     PHP's released student
  svm download php-bundles     PHP's five motion bundles, as released
  svm download all             everything
  svm download --list          what there is, and what is already here

``assets.toml`` next to this file lists every file with its size, SHA-256 and
sources. A file is checked before it is unpacked, and an asset that is already
in place is left alone. ``SVM_ASSET_MIRROR=<directory or URL>`` names a place
that is tried first, for machines that cannot reach the sources; ``SVM_HOME``
moves ``data/`` and ``external/`` off the repository.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tarfile
import tomllib
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from supervisualmimic import paths

_MANIFEST = Path(__file__).with_name("assets.toml")
_STAMP = ".asset.json"
"""In an unpacked asset: which archive it came from."""
_CHUNK = 1 << 20


@dataclass(frozen=True)
class Asset:
  name: str
  summary: str
  file: str
  size: int
  sha256: str
  sources: tuple[str, ...]
  to: str
  member: str = ""
  default: bool = False
  group: str = ""

  @property
  def target(self) -> Path:
    return paths.home() / self.to

  def installed(self) -> bool:
    """Whether this very archive has been unpacked into ``target``."""
    try:
      stamp = json.loads((self.target / _STAMP).read_text())
    except (OSError, json.JSONDecodeError):
      return False
    return stamp.get("sha256") == self.sha256


def load_manifest(path: Path = _MANIFEST) -> dict[str, Asset]:
  with path.open("rb") as stream:
    entries = tomllib.load(stream)
  return {
    name: Asset(name=name, **{**entry, "sources": tuple(entry["sources"])})
    for name, entry in entries.items()
  }


def select(manifest: dict[str, Asset], names: list[str]) -> list[Asset]:
  """The assets ``names`` ask for: asset names, group names or ``all``; the
  default set when there are none."""
  if not names:
    return [asset for asset in manifest.values() if asset.default]
  chosen: dict[str, Asset] = {}
  for name in names:
    if name == "all":
      matches = list(manifest.values())
    else:
      matches = [a for a in manifest.values() if name in (a.name, a.group)]
    if not matches:
      known = sorted({*manifest, *(a.group for a in manifest.values() if a.group)})
      raise SystemExit(
        f"[ERROR] Unknown asset {name!r}; choose from all, {', '.join(known)}"
      )
    chosen.update({asset.name: asset for asset in matches})
  return list(chosen.values())


def _megabytes(size: int) -> str:
  return f"{size / 1e6:.0f} MB"


def _sha256(path: Path) -> str:
  digest = hashlib.sha256()
  with path.open("rb") as stream:
    for chunk in iter(lambda: stream.read(_CHUNK), b""):
      digest.update(chunk)
  return digest.hexdigest()


def _verified(path: Path, asset: Asset) -> bool:
  return (
    path.is_file()
    and path.stat().st_size == asset.size
    and _sha256(path) == asset.sha256
  )


def _fetch_url(url: str, destination: Path, size: int) -> None:
  request = urllib.request.Request(url, headers={"User-Agent": "supervisualmimic"})
  done, shown = 0, -1
  with urllib.request.urlopen(request, timeout=60) as response:
    with destination.open("wb") as stream:
      for chunk in iter(lambda: response.read(_CHUNK), b""):
        stream.write(chunk)
        done += len(chunk)
        tenth = 10 * done // max(size, 1)
        if tenth != shown:
          shown = tenth
          print(f"\r         {_megabytes(done)} of {_megabytes(size)}", end="")
  print()


def _fetch(source: str, destination: Path, asset: Asset) -> None:
  """Bring ``asset``'s archive from ``source`` to ``destination``."""
  if source.startswith("gdrive:"):
    import gdown

    result = gdown.download(id=source.removeprefix("gdrive:"), output=str(destination))
    if result is None:
      raise OSError("Google Drive did not serve the file")
  elif source.startswith(("https://", "http://", "file://")):
    _fetch_url(source, destination, asset.size)
  else:
    shutil.copyfile(Path(source).expanduser(), destination)


def _sources(asset: Asset) -> list[str]:
  mirror = os.environ.get("SVM_ASSET_MIRROR")
  if not mirror:
    return list(asset.sources)
  return [f"{mirror.rstrip('/')}/{asset.file}", *asset.sources]


def _download(asset: Asset, archive: Path) -> None:
  """Leave ``asset``'s verified archive at ``archive``."""
  if _verified(archive, asset):
    print(f"         using {archive}")
    return
  partial = archive.with_name(archive.name + ".part")
  failures = []
  for source in _sources(asset):
    print(f"         from {source}")
    try:
      _fetch(source, partial, asset)
    except Exception as error:  # every kind of failure moves on to the next source
      failures.append(f"{source}: {type(error).__name__}: {error}")
      continue
    if _verified(partial, asset):
      partial.replace(archive)
      return
    failures.append(f"{source}: the file's size or SHA-256 is not the expected one")
  partial.unlink(missing_ok=True)
  raise SystemExit(
    f"[ERROR] Could not fetch {asset.file}:\n  "
    + "\n  ".join(failures)
    + "\n        Fetch it by hand into a directory and name that directory in"
    " SVM_ASSET_MIRROR,\n        or see docs/DATA.md."
  )


def _unpack(asset: Asset, archive: Path) -> None:
  target = asset.target
  staging = target.with_name(f".{target.name}.unpacking")
  shutil.rmtree(staging, ignore_errors=True)
  staging.mkdir(parents=True)
  try:
    with tarfile.open(archive) as bundle:
      bundle.extractall(staging, filter="data")
    content = staging / asset.member if asset.member else staging
    if not content.is_dir():
      raise SystemExit(f"[ERROR] {asset.file} has no directory {asset.member!r}")
    stamp = {"asset": asset.name, "file": asset.file, "sha256": asset.sha256}
    (content / _STAMP).write_text(json.dumps(stamp) + "\n")
    if target.exists():
      shutil.rmtree(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    content.rename(target)
  finally:
    shutil.rmtree(staging, ignore_errors=True)


def install(asset: Asset, cache: Path, force: bool = False, keep: bool = False) -> bool:
  """Put ``asset`` in place. Returns whether anything was fetched or unpacked."""
  target = asset.target
  if asset.installed() and not force:
    print(f"[ OK ] {asset.name}: {target}")
    return False
  if target.exists() and any(target.iterdir()) and not force:
    if not (target / _STAMP).is_file():
      raise SystemExit(
        f"[ERROR] {target} exists and was not put there by `svm download`.\n"
        "        Move it away, or pass --force to replace it."
      )
  print(f"[ .. ] {asset.name}: {asset.file} ({_megabytes(asset.size)})")
  cache.mkdir(parents=True, exist_ok=True)
  archive = cache / asset.file
  _download(asset, archive)
  _unpack(asset, archive)
  if not keep:
    archive.unlink()
  print(f"[ OK ] {asset.name}: {target}")
  return True


def _list(manifest: dict[str, Asset]) -> None:
  width = max(map(len, manifest))
  print(f"Files go under {paths.home()}\n")
  for asset in manifest.values():
    state = "here" if asset.installed() else "    "
    mark = "*" if asset.default else " "
    print(
      f" {mark} {asset.name:<{width}}  {_megabytes(asset.size):>7}  {state}  "
      f"{asset.to}\n   {'':<{width}}  {asset.summary}"
    )
  groups = sorted({asset.group for asset in manifest.values() if asset.group})
  print(f"\n * fetched by a plain `svm download`. Groups: all, {', '.join(groups)}")


def main(argv: list[str] | None = None) -> None:
  parser = argparse.ArgumentParser(
    prog="svm download",
    description=__doc__,
    formatter_class=argparse.RawDescriptionHelpFormatter,
  )
  parser.add_argument("names", nargs="*", help="assets or groups; default set if none")
  parser.add_argument("--list", action="store_true", help="show the assets and exit")
  parser.add_argument("--force", action="store_true", help="fetch and unpack again")
  parser.add_argument(
    "--keep-archives", action="store_true", help="keep the archives in downloads/"
  )
  args = parser.parse_args(argv)

  manifest = load_manifest()
  if args.list:
    _list(manifest)
    return
  chosen = select(manifest, args.names)
  missing = [a for a in chosen if args.force or not a.installed()]
  if missing:
    total = sum(asset.size for asset in missing)
    print(f"Fetching {len(missing)} file(s), {_megabytes(total)}, into {paths.home()}")
  cache = paths.home() / "downloads"
  for asset in chosen:
    install(asset, cache, force=args.force, keep=args.keep_archives)
  if cache.is_dir() and not any(cache.iterdir()):
    cache.rmdir()


if __name__ == "__main__":
  main()

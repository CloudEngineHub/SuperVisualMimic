"""``svm download``: the manifest, and unpacking a checked archive."""

from __future__ import annotations

import hashlib
import tarfile
from pathlib import Path

import pytest

from supervisualmimic import assets
from supervisualmimic.assets import Asset


def _archive(directory: Path, member: str = "clips_v1") -> Path:
  """A tarball with ``<member>/train/a.npz``."""
  source = directory / "source" / member / "train"
  source.mkdir(parents=True)
  (source / "a.npz").write_bytes(b"a clip")
  path = directory / "mirror" / "clips.tar.gz"
  path.parent.mkdir()
  with tarfile.open(path, "w:gz") as bundle:
    bundle.add(directory / "source" / member, arcname=member)
  return path


def _asset(archive: Path, **changes) -> Asset:
  settings = dict(
    name="clips",
    summary="test clips",
    file=archive.name,
    size=archive.stat().st_size,
    sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
    sources=(str(archive),),
    to="data/clips",
    member="clips_v1",
  )
  return Asset(**{**settings, **changes})


@pytest.fixture
def home(tmp_path, monkeypatch):
  monkeypatch.setenv("SVM_HOME", str(tmp_path / "home"))
  monkeypatch.delenv("SVM_ASSET_MIRROR", raising=False)
  return tmp_path / "home"


def test_the_manifest_is_complete():
  manifest = assets.load_manifest()
  for asset in manifest.values():
    assert len(asset.sha256) == 64 and asset.size > 0 and asset.sources
    assert not Path(asset.to).is_absolute()
  defaults = {a.name for a in assets.select(manifest, [])}
  # Only clips: no trained policy is distributed.
  assert defaults == {"parkour16", "php5"}
  assert all(asset.to.startswith(("data/", "external/")) for asset in manifest.values())
  assert len(assets.select(manifest, ["php-bundles"])) == 5
  assert len(assets.select(manifest, ["all"])) == len(manifest)
  with pytest.raises(SystemExit, match="php-student"):
    assets.select(manifest, ["nope"])


def test_install_unpacks_the_member_and_is_done_once(tmp_path, home):
  asset = _asset(_archive(tmp_path))
  assert not asset.installed()
  assert assets.install(asset, home / "downloads")
  assert (home / "data/clips/train/a.npz").read_bytes() == b"a clip"
  assert asset.installed()
  # The archive is not kept, and a second call has nothing to do.
  assert not (home / "downloads" / asset.file).exists()
  assert not assets.install(asset, home / "downloads")


def test_a_wrong_checksum_installs_nothing(tmp_path, home):
  asset = _asset(_archive(tmp_path), sha256="0" * 64)
  with pytest.raises(SystemExit, match="SHA-256"):
    assets.install(asset, home / "downloads")
  assert not (home / "data/clips").exists()


def test_the_mirror_is_tried_first_and_a_dead_source_is_passed_over(
  tmp_path, home, monkeypatch
):
  archive = _archive(tmp_path)
  asset = _asset(archive, sources=(str(tmp_path / "gone.tar.gz"),))
  with pytest.raises(SystemExit, match="Could not fetch"):
    assets.install(asset, home / "downloads")
  monkeypatch.setenv("SVM_ASSET_MIRROR", str(archive.parent))
  assert assets.install(asset, home / "downloads")
  assert asset.installed()


def test_a_directory_of_the_users_is_not_replaced(tmp_path, home):
  asset = _asset(_archive(tmp_path))
  (home / "data/clips").mkdir(parents=True)
  (home / "data/clips/mine.npz").write_bytes(b"mine")
  with pytest.raises(SystemExit, match="--force"):
    assets.install(asset, home / "downloads")
  assert (home / "data/clips/mine.npz").exists()
  assert assets.install(asset, home / "downloads", force=True)
  assert not (home / "data/clips/mine.npz").exists()

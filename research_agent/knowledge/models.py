"""Explicit public model download with pinned revision and LFS checksum checks."""
from pathlib import Path
from urllib.parse import quote
import hashlib
import os
import shutil
import requests
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from .store import read, write, safe_path


def range_download(url, path, length, content_sha256=None):
    """Durable verified segments survive failed requests and process restarts.

    Segment hashes detect local corruption; the caller's official LFS SHA256 verifies
    the final artifact. Never infer progress from a preallocated file's apparent size.
    """
    path = Path(path)
    parts = path.with_name(path.name + ".segments")
    parts.mkdir(parents=True, exist_ok=True)
    identity = {"url": url, "length": length, "chunk_bytes": 1024*1024}
    if content_sha256:
        identity["sha256"] = content_sha256
    if (parts/"source.json").exists():
        old_identity = read(parts/"source.json")
        # Safely upgrade an older journal that predates the optional official
        # digest. Segment hashes and the final official digest are still checked.
        if "sha256" not in old_identity and content_sha256:
            old_identity["sha256"] = content_sha256
        if old_identity != identity:
            raise ValueError("Segment source changed; use a new download destination")
    write(parts/"source.json", identity)
    step = 1024*1024
    local = threading.local()
    def session():
        if not hasattr(local, "session"):
            local.session = requests.Session()
        return local.session
    def valid(start):
        target = parts/f"{start:012d}.chunk"
        proof = target.with_suffix(".json")
        if target.exists() and proof.exists():
            data = target.read_bytes()
            return len(data) == min(step, length-start) and hashlib.sha256(data).hexdigest() == read(proof)["sha256"]
        return False
    def chunk(start):
        end = min(length-1, start+step-1)
        for attempt in range(5):
            try:
                began = time.monotonic()
                with session().get(url, headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}, stream=True, timeout=(10, 15)) as r:
                    if r.status_code != 206 or r.headers.get("Content-Range") != f"bytes {start}-{end}/{length}":
                        raise ValueError("Server did not honor exact byte range")
                    data = bytearray()
                    for payload in r.iter_content(65536):
                        if time.monotonic()-began > 60:
                            raise requests.Timeout("Segment wall-clock limit exceeded")
                        data.extend(payload)
                    if len(data) != end-start+1:
                        raise ValueError("Truncated model segment")
                    target = parts/f"{start:012d}.chunk"
                    temporary = target.with_suffix(".tmp")
                    temporary.write_bytes(data)
                    temporary.replace(target)
                    write(target.with_suffix(".json"), {"sha256": hashlib.sha256(data).hexdigest()})
                    return len(data)
            except (requests.RequestException, ValueError):
                if attempt == 4: raise
                time.sleep(min(2**attempt, 8))
    pending = [start for start in range(0, length, step) if not valid(start)]
    count = length-sum(min(step, length-start) for start in pending)
    print(f"Verified download progress: {count}/{length}; pending segments: {len(pending)}", flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(chunk, start) for start in pending]
        try:
            for future in as_completed(futures):
                received = future.result()
                count += received
                if count//(10*step) != (count-received)//(10*step):
                    print(f"Downloaded {count}/{length} bytes", flush=True)
        except BaseException:
            for future in futures: future.cancel()
            raise
    with path.open("wb") as output:
        for start in range(0, length, step):
            if not valid(start): raise ValueError("Invalid segment before assembly")
            output.write((parts/f"{start:012d}.chunk").read_bytes())


def _drop_segments(path):
    """Remove range-download segments once the final file has passed the official hash check."""
    segments = path.with_suffix(path.suffix+".part").with_name(path.name+".part.segments")
    if segments.is_dir():
        shutil.rmtree(segments, ignore_errors=True)


def fetch(repo, destination, revision_name="main", prefixes=()):
    from filelock import FileLock
    Path(destination).mkdir(parents=True, exist_ok=True)
    with FileLock(str(Path(destination)/".fetch.lock"), timeout=1800):
        return _fetch(repo, destination, revision_name, prefixes)


def _fetch(repo, destination, revision_name="main", prefixes=()):
    destination = Path(destination)
    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    response = requests.get(f"{endpoint}/api/models/{repo}/revision/{revision_name}?blobs=true", timeout=(15, 30))
    response.raise_for_status()
    info = response.json()
    revision = info["sha"]
    siblings = info["siblings"]
    names = {s["rfilename"] for s in siblings}
    weight = "model.safetensors" if "model.safetensors" in names else "pytorch_model.bin"
    records = []
    for item in siblings:
        name = item["rfilename"]
        allowed = name == weight or ("/" not in name and name.endswith((".json", ".txt", ".model"))) or name == "1_Pooling/config.json"
        if prefixes:
            allowed = any(name.startswith(prefix) for prefix in prefixes) and name.endswith((".safetensors", ".json"))
        if not allowed:
            continue
        path = safe_path(destination, name)
        expected = item.get("lfs", {}).get("sha256")
        blob_id = item.get("blobId")
        def verified(data):
            if item.get("size") is not None and len(data) != item["size"]: return False
            if expected: return hashlib.sha256(data).hexdigest() == expected
            if blob_id: return hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest() == blob_id
            return False
        if path.exists() and verified(path.read_bytes()):
            records.append({"file": name, "bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
            _drop_segments(path)
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        # Public CDN may cache main while a commit-specific large-file URL stalls.
        # LFS checksum still binds bytes to the pinned API revision.
        ref = revision_name if expected else revision
        url = f"{endpoint}/{repo}/resolve/{ref}/{quote(name)}"
        temporary = path.with_suffix(path.suffix+".part")
        digest = hashlib.sha256()
        if expected and item.get("size", 0) > 8*1024*1024:
            range_download(url, temporary, item["size"], expected)
            with temporary.open("rb") as source:
                for chunk in iter(lambda: source.read(8*1024*1024), b""):
                    digest.update(chunk)
        else:
            with requests.get(url, stream=True, timeout=(15, 45)) as stream:
                stream.raise_for_status()
                with temporary.open("wb") as output:
                    for chunk in stream.iter_content(65536):
                        output.write(chunk); digest.update(chunk)
        if expected and digest.hexdigest() != expected:
            raise ValueError("Model weight checksum mismatch")
        if item.get("size") and temporary.stat().st_size != item["size"]:
            raise ValueError("Model file size mismatch")
        if not verified(temporary.read_bytes()):
            raise ValueError("Official model object hash mismatch")
        temporary.replace(path)
        records.append({"file": name, "bytes": path.stat().st_size, "sha256": digest.hexdigest()})
        _drop_segments(path)
    write(destination/"download-provenance.json", {"repo": repo, "revision": revision, "files": records})
    return str(destination)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DOCLING_DIR = PROJECT_ROOT/"data/models/docling"
# Revisions of the local models used in the recorded experiments. layout.py only
# uses DOCLING_DIR when both Docling folders below carry download provenance.
DOCLING_MODELS = (
    ("ds4sd/docling-layout-heron", "8f39ad3c0b4c58e9c2d2c84a38465abf757272d8", ()),
    ("ds4sd/docling-models", "fc0f2d45e2218ea24bce5045f58a389aed16dc23", ("model_artifacts/tableformer/accurate",)),
)
# LocalModels looks for <model cache>/<repo name>/download-provenance.json.
RETRIEVAL_MODELS = (
    ("intfloat/multilingual-e5-small", "614241f622f53c4eeff9890bdc4f31cfecc418b3"),
    ("cross-encoder/mmarco-mMiniLMv2-L12-H384-v1", "1427fd652930e4ba29e8149678df786c240d8825"),
)


def fetch_project_models(with_retrieval=False, model_cache=None):
    """Download pinned models into the folders the pipeline reads; no symlinks are used."""
    results = []
    for repo, revision, prefixes in DOCLING_MODELS:
        results.append({"repo": repo, "revision": revision,
                        "path": fetch(repo, DOCLING_DIR/repo.replace("/", "--"), revision, prefixes)})
    if with_retrieval:
        cache = Path(model_cache) if model_cache else PROJECT_ROOT/"data/models"
        for repo, revision in RETRIEVAL_MODELS:
            results.append({"repo": repo, "revision": revision,
                            "path": fetch(repo, cache/repo.split("/")[-1], revision)})
    return results

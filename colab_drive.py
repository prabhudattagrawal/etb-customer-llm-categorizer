"""Sync Colab project outputs to a user-provided Google Drive folder."""
import hashlib
from pathlib import Path


_DRIVE_SERVICE = None
_FOLDER_MIME_TYPE = "application/vnd.google-apps.folder"
_SAFE_CSV_FILES = {"confusion_matrix.csv", "feature_importance.csv"}


def _drive_service():
    global _DRIVE_SERVICE
    if _DRIVE_SERVICE is None:
        from google.colab import auth
        import google.auth
        from googleapiclient.discovery import build

        auth.authenticate_user()
        credentials, _ = google.auth.default()
        _DRIVE_SERVICE = build("drive", "v3", credentials=credentials, cache_discovery=False)
    return _DRIVE_SERVICE


def _query_files(service, parent_id: str, name: str):
    escaped_name = name.replace("\\", "\\\\").replace("'", "\\'")
    response = service.files().list(
        q=f"name = '{escaped_name}' and '{parent_id}' in parents and trashed = false",
        fields="files(id,name,mimeType,md5Checksum)",
        pageSize=100,
        includeItemsFromAllDrives=True,
        supportsAllDrives=True,
    ).execute()
    return response.get("files", [])


def _list_children(service, parent_id: str):
    children = []
    page_token = None
    while True:
        response = service.files().list(
            q=f"'{parent_id}' in parents and trashed = false",
            fields="nextPageToken,files(id,name,mimeType,md5Checksum)",
            pageSize=1000,
            pageToken=page_token,
            includeItemsFromAllDrives=True,
            supportsAllDrives=True,
        ).execute()
        children.extend(response.get("files", []))
        page_token = response.get("nextPageToken")
        if not page_token:
            return children


def _find_folder(service, parent_id: str, name: str):
    folders = [
        item for item in _query_files(service, parent_id, name)
        if item.get("mimeType") == _FOLDER_MIME_TYPE
    ]
    return folders[0]["id"] if folders else None


def _get_or_create_folder(service, parent_id: str, name: str) -> str:
    existing_id = _find_folder(service, parent_id, name)
    if existing_id:
        return existing_id

    folder = service.files().create(
        body={"name": name, "mimeType": _FOLDER_MIME_TYPE, "parents": [parent_id]},
        fields="id",
        supportsAllDrives=True,
    ).execute()
    return folder["id"]


def restore_drive_folder(
    project_root: Path,
    drive_folder_id: str,
    relative_path: Path,
    service=None,
) -> bool:
    """Restore a Drive subfolder into the project tree; return False if it is absent."""
    from googleapiclient.http import MediaIoBaseDownload

    service = service or _drive_service()
    root = service.files().get(
        fileId=drive_folder_id,
        fields="id,name,mimeType",
        supportsAllDrives=True,
    ).execute()
    if root.get("mimeType") != _FOLDER_MIME_TYPE:
        raise ValueError(f"Google Drive target {drive_folder_id} is not a folder.")

    relative_path = Path(relative_path)
    if relative_path.is_absolute() or ".." in relative_path.parts:
        raise ValueError("relative_path must stay inside the project root.")
    remote_folder_id = drive_folder_id
    for part in relative_path.parts:
        remote_folder_id = _find_folder(service, remote_folder_id, part)
        if remote_folder_id is None:
            return False

    local_root = Path(project_root) / relative_path
    restored = 0

    def restore_folder(folder_id: str, local_dir: Path):
        nonlocal restored
        local_dir.mkdir(parents=True, exist_ok=True)
        for item in _list_children(service, folder_id):
            name = item["name"]
            if name in {".", ".."} or "/" in name:
                raise ValueError(f"Unsafe Google Drive item name: {name!r}")
            local_path = local_dir / name
            if item.get("mimeType") == _FOLDER_MIME_TYPE:
                restore_folder(item["id"], local_path)
                continue
            if local_path.is_file() and item.get("md5Checksum") == _md5(local_path):
                continue

            request = service.files().get_media(
                fileId=item["id"],
                supportsAllDrives=True,
            )
            local_path.parent.mkdir(parents=True, exist_ok=True)
            with local_path.open("wb") as destination:
                downloader = MediaIoBaseDownload(
                    destination,
                    request,
                    chunksize=32 * 1024 * 1024,
                )
                finished = False
                while not finished:
                    _, finished = downloader.next_chunk()
            restored += 1

    restore_folder(remote_folder_id, local_root)
    print(f"Restored {restored} model files from Google Drive to {local_root}.")
    return True


def _md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _should_sync(path: Path, include_customer_data: bool) -> bool:
    if include_customer_data:
        return True
    if path.suffix.lower() in {".csv", ".parquet", ".jsonl"}:
        return path.name in _SAFE_CSV_FILES
    return True


def _upload_file(service, local_path: Path, parent_id: str, remote_files):
    from googleapiclient.http import MediaFileUpload

    local_checksum = _md5(local_path)
    matching = [
        item for item in remote_files
        if item.get("mimeType") != _FOLDER_MIME_TYPE
    ]
    existing = matching[0] if matching else None
    if existing and existing.get("md5Checksum") == local_checksum:
        return False

    media = MediaFileUpload(
        str(local_path),
        chunksize=32 * 1024 * 1024,
        resumable=True,
    )
    if existing:
        service.files().update(
            fileId=existing["id"],
            media_body=media,
            fields="id",
            supportsAllDrives=True,
        ).execute()
    else:
        service.files().create(
            body={"name": local_path.name, "parents": [parent_id]},
            media_body=media,
            fields="id",
            supportsAllDrives=True,
        ).execute()
    return True


def sync_project_outputs(
    project_root: Path,
    drive_folder_id: str,
    include_customer_data: bool = False,
    service=None,
):
    """Sync trained_output/ and optionally data/ without deleting Drive files."""
    service = service or _drive_service()
    root = service.files().get(
        fileId=drive_folder_id,
        fields="id,name,mimeType",
        supportsAllDrives=True,
    ).execute()
    if root.get("mimeType") != _FOLDER_MIME_TYPE:
        raise ValueError(f"Google Drive target {drive_folder_id} is not a folder.")

    project_root = Path(project_root)
    uploaded = 0
    unchanged = 0
    skipped = 0
    top_level_dirs = ["trained_output"]
    if include_customer_data:
        top_level_dirs.append("data")
    elif (project_root / "data").is_dir():
        skipped += sum(1 for path in (project_root / "data").rglob("*") if path.is_file())

    for dirname in top_level_dirs:
        local_root = project_root / dirname
        if not local_root.is_dir():
            continue
        remote_root_id = _get_or_create_folder(service, drive_folder_id, dirname)
        folder_ids = {Path("."): remote_root_id}
        for local_path in sorted(local_root.rglob("*")):
            if not local_path.is_file():
                continue
            relative_path = local_path.relative_to(local_root)
            if any(part in {".ipynb_checkpoints", "__pycache__"} for part in relative_path.parts):
                skipped += 1
                continue
            if not _should_sync(local_path, include_customer_data):
                skipped += 1
                continue

            parent_path = relative_path.parent
            parent_id = folder_ids[Path(".")]
            current_path = Path(".")
            for part in parent_path.parts:
                current_path /= part
                if current_path not in folder_ids:
                    folder_ids[current_path] = _get_or_create_folder(service, parent_id, part)
                parent_id = folder_ids[current_path]

            remote_files = _query_files(service, parent_id, local_path.name)
            if _upload_file(service, local_path, parent_id, remote_files):
                uploaded += 1
            else:
                unchanged += 1

    print(
        f"Google Drive sync complete: {uploaded} uploaded, {unchanged} unchanged, "
        f"{skipped} customer-data files skipped."
    )

# AGENTS.md - Developer & AI Agent Context Guide

This document provides architectural context, development guidelines, CLI flags, database schemas, and operational instructions for AI agents working on or maintaining this codebase.

---

## 1. Project Overview

`birdbuddy-downloader` is a Python utility that connects to the unofficial Bird Buddy GraphQL API (via `pybirdbuddy`) to automatically download photos and videos captured across all connected camera feeders.

### Core Capabilities
- **De-Duplication**: Tracks downloaded media items in a local SQLite database (`birdbuddy_downloader.db`).
- **Timestamp & EXIF Preservation**: Sets file `mtime`/`atime` and embeds EXIF date metadata into downloaded JPEG images.
- **XMP Sidecars**: Writes `<file>.xmp` next to each photo/video with capture time, caption, feeder city/country, hierarchical `Bird Buddy/{Species,Feeder,City}/…` tags and media/sighting IDs (`--no-xmp` to disable).
- **Custom Templating**: Dynamic subdirectory (`--dir-template`) and filename (`--filename-template`) generation with support for detection/postcard event grouping (`{detection_id}`, `{postcard_id}`, `{sighting_id}`).
- **Incremental Syncing**: Uses the latest DB capture timestamp minus a 2-hour buffer (`--buffer-hours 2.0`) as the cutoff point to halt feed pagination early for maximum efficiency.
- **Automated Database Cleanup**: Automatically purges database records older than 14 days (`--db-retention-days 14`) after each run.
- **Web Authentication**: Guests get read-only access; writes require login. `user`/`admin` roles, scrypt password hashing, session cookies, passkeys (WebAuthn via `webauthn`), per-user API keys, and an admin runtime-settings page (see `auth.py`).
- **Web Status Dashboard**: Embedded web interface (`--web-port 8080`) displaying sync interval, last sync timestamp/status, next sync countdown, and per-feeder download breakdown across the past hour, day (24h), and week (7d).
- **Persistent Auth & Session Resilience**: Retains OAuth tokens across intervals, refreshing access tokens without triggering repeated full password logins.
- **Robust Sockets & Timeouts**: Granular connection (`15s`) and socket read (`30s`) timeouts prevent network stalls from hanging the daemon.
- **Account & Hardware Reporting**: Detailed camera information (`--info`), including battery level, food level, Wi-Fi signal, date ranges, and species counts.
- **Dry-Run Mode**: Non-destructive preview (`--dry-run`) of files to be downloaded versus skipped.
- **Graceful Termination**: Handles `SIGINT` (Ctrl-C) and `SIGTERM` instantly, cancelling network streams and cleaning up temporary `.tmp` download files.

---

## 2. Directory Structure & Key Files

```text
birdbuddy-downloader/
├── .github/
│   └── workflows/
│       └── docker-publish.yml # GitHub Actions CI/CD to build & push container
├── AGENTS.md                  # Context & guidelines for AI agents
├── LICENSE                    # MIT License file
├── README.md                  # End-user documentation
├── Containerfile              # Container build definition (exposes 8080)
├── docker-compose.yml         # Docker Compose configuration
├── podman-compose.yml         # Podman Compose configuration
├── downloader.py              # Main Python application entry point
├── auth.py                    # Web auth: users, sessions, passkeys, API keys, roles, settings
├── requirements.txt           # Python dependency requirements
├── .env                       # Local credentials (USERNAME, PASSWORD) - DO NOT COMMIT
├── .env.example               # Template environment configuration
├── .gitignore                 # Standard git ignore patterns
├── birdbuddy_downloader.db    # SQLite database (auto-created at runtime)
├── venv/                      # Python virtual environment (auto-created)
└── downloads/                 # Default directory for saved media
```

---

## 3. Python Environment & Setup

- **Python Version**: Python 3.12+ (required by the pinned NumPy; the container uses Python 3.14)
- **Virtual Environment**: `./venv/`
- **Execution Rule**: Always execute Python commands using the virtual environment interpreter:
  ```bash
  ./venv/bin/python3 downloader.py [FLAGS]
  ```

### Dependencies
Versions are pinned exactly in `requirements.txt` and in the model-builder stage of `Containerfile`. Bump the pins to update the container; otherwise cached build layers keep the old versions.

- `pybirdbuddy`: Unofficial GraphQL client for Bird Buddy.
- `python-dotenv`: Environment variable loading from `.env`.
- `piexif` & `pillow`: EXIF manipulation and image handling.
- `opencv-python-headless` & `numpy`: Image sharpness calculation (variance of Laplacian).
- `requests` & `aiohttp`: HTTP requests, async downloading, and embedded web status server.
- `webauthn`: Passkey (WebAuthn) registration and authentication for the web dashboard.

---

## 4. Architecture & Implementation Details (`downloader.py`)

### Database Schema (`birdbuddy_downloader.db`)
```sql
CREATE TABLE IF NOT EXISTS downloaded_media (
    media_id TEXT PRIMARY KEY,
    feeder_id TEXT,
    feeder_name TEXT,
    species_name TEXT,
    media_type TEXT,
    created_at TEXT,
    downloaded_at TEXT,
    file_path TEXT,
    sighting_id TEXT,
    bird_score REAL,
    bird_detected INTEGER DEFAULT 0,
    sharpness_score REAL,
    is_deleted INTEGER DEFAULT 0,
    trash_path TEXT,
    deleted_at TEXT,
    location_city TEXT,
    location_country TEXT
);
CREATE INDEX IF NOT EXISTS idx_downloaded_at ON downloaded_media(downloaded_at);
CREATE INDEX IF NOT EXISTS idx_feeder_name ON downloaded_media(feeder_name);
CREATE INDEX IF NOT EXISTS idx_created_at ON downloaded_media(created_at);
CREATE INDEX IF NOT EXISTS idx_sighting_id ON downloaded_media(sighting_id);
CREATE INDEX IF NOT EXISTS idx_bird_score ON downloaded_media(bird_score);
CREATE INDEX IF NOT EXISTS idx_is_deleted ON downloaded_media(is_deleted);
```

Auth tables (created by `auth.init_auth_db()`, see `AUTH_SCHEMA` in `auth.py`):
- `users(id, username UNIQUE NOCASE, password_hash, role CHECK IN ('user','admin'), webauthn_user_id, created_at, password_changed_at)`
- `sessions(token_hash PK, user_id → users ON DELETE CASCADE, created_at, expires_at, last_seen_at)`: only SHA-256 of the cookie token is stored; 14-day sliding expiry.
- `passkeys(credential_id PK, user_id → users, public_key, sign_count, name, transports, created_at, last_used_at)`
- `api_keys(id, user_id → users, name, prefix, key_hash UNIQUE, created_at, last_used_at)`: only SHA-256 of the key is stored.
- `settings(key PK, value JSON, updated_at, updated_by)`: admin overrides applied onto `args` at startup by `apply_settings_overrides()`.

### Web Authentication (`auth.py`)
- `auth_middleware` resolves `request["user"]` from the `bbd_session` cookie, else `X-API-Key` / `Authorization: Bearer`. Non-GET requests not authenticated by API key must pass an Origin / `Sec-Fetch-Site` same-origin check (CSRF).
- Guard handlers with `@auth.require_role("user")` or `@auth.require_role("admin")` (401 anonymous, 403 insufficient role). Any new mutating or config endpoint **must** use one of these.
- `ensure_initial_admin()` creates `admin` with a random password logged at WARNING when the users table is empty (web mode only). `--reset-password USERNAME` is the CLI recovery path (prompts via `getpass` on a TTY; otherwise prints a generated password).
- `users.must_change_password` marks any password the user did not choose (bootstrap, admin-created/reset, CLI-generated). While set, `require_role` refuses session requests with 403 `code: "password_change_required"` except handlers declared with `allow_pending_password_change=True` (change password). API keys are not affected. Always pass `must_change_password=True` to `create_user`/`set_user_password` for such passwords.
- `_hash_token()` (SHA-256) is only for server-generated 256-bit secrets (session tokens, API keys). Never use it for passwords; those use scrypt via `hash_password()`.
- Passkeys require `WEB_PUBLIC_URL` (RP ID = hostname, expected origin = scheme+host). Challenges are single-use, kept in memory for 5 minutes.
- `SETTINGS_SPEC` whitelists web-editable settings with parsers/validators. Never add credentials, paths or bind addresses to it.
- Endpoints: `/api/auth/{me,login,logout}`, `/api/auth/passkey/login/{options,verify}`, `/api/account/{password,passkeys,api-keys}`, `/api/admin/{users,settings}`.

### Key Functions & Classes
- `BirdBuddyDownloader`: Main orchestrator class handling authentication, API queries, feed pagination, state tracking, and media downloading.
- `detect_birds()`: Analyzes downloaded images via OpenCV DNN (`cv2.dnn`) with an ONNX YOLO object detector (default YOLO26-L, COCO class 14 = bird) to calculate bird presence likelihood and confidence score. Images are letterboxed by `letterbox_blob()` (aspect ratio kept, gray padding), never stretched; stretching cut detection rates sharply in testing (see README "Bird Detection Model Selection").
- `get_recent_sightings()`: Queries media grouped by `sighting_id` (default: downloaded in the past 7 days), tagging the highest bird likelihood photo (`is_best_view = True`, `best_score`) per sighting and tracking active vs removed items. Optional filters: capture-time `start`/`end` (parsed in Python because `created_at` formats vary), `feeders`/`species` (COALESCEd display names), `media_types`, `include_removed`, `min_score`/`max_score` (sighting best score) and free-text `q`.
- `get_filter_options()`: Distinct feeders/species and the capture date range, served by `/api/sightings/filters` for the dashboard's filter bar.
- `soft_delete_media()` / `restore_media()`: Safely moves deleted files to `.trash/` or restores them to original path.
- `cleanup_old_db_records()`: Purges records older than `--db-retention-days` (default 14 days); permanently removes aged `.trash/` files from disk while preserving active files.
- `get_feeder_download_stats()`: Queries SQLite for per-feeder download breakdown (past hour, 24 hours, 7 days, all-time totals, and recent activity).
- `create_web_app()`: Sets up the asynchronous `aiohttp.web` dashboard serving HTML and `/api/status`, `/api/sightings`, `/api/sightings/filters`, `/api/media/{id}/view`, `/api/media/{id}/thumb`, `/api/media/delete`, `/api/media/restore`, `/api/sync` endpoints, plus the auth routes registered by `auth.setup_auth()`.
- `get_latest_download_timestamp()`: Finds the max `created_at` timestamp in SQLite to calculate the incremental sync cutoff.
- `build_template_vars()`: Generates a dictionary of metadata placeholders (`feeder_name`, `species_name`, `detection_id`, `postcard_id`, `sighting_id`, `year`, `month`, `day`, `media_id_short`, etc.).
- `render_dest_path()`: Safely formats directory and filename strings using `SafeDict` to prevent `KeyError` crashes, sanitizes path components, and ensures correct extensions (`.jpg`/`.mp4`).
- `feeder_location()`: Returns `(city, country)` from a feeder dict (nested `location{city,country}` for owner feeders, flat `locationCity`/`locationCountry` for member feeders and collection media nodes). `process_media_item()` falls back to `feeders_map[feeder_id]` when the caller passes no location.
- `build_xmp_sidecar()` / `write_xmp_sidecar()`: Render and atomically write the `<file>.xmp` sidecar. `process_media_item()` writes it after download and backfills a missing sidecar (and missing location columns via `update_media_location()`) for files already on disk. `soft_delete_media()`, `restore_media()` and `cleanup_old_db_records()` move or purge the sidecar together with its media file via `move_xmp_sidecar()`.
- `download_file()`: Downloads files atomically to `.tmp` files first with explicit socket timeouts, replacing destination upon completion.
- `apply_timestamps_and_exif()`: Writes EXIF `DateTimeOriginal`, `DateTimeDigitized`, `DateTime` in the local timezone (`TZ`) with the matching `OffsetTime`/`OffsetTimeOriginal`/`OffsetTimeDigitized` tags, and updates file system modification time (`os.utime`).

---

## 5. CLI Arguments Quick Reference

| Argument | Default | Description |
| :--- | :--- | :--- |
| `--env-file` | `.env` | Path to `.env` file containing credentials |
| `--username` | Env `USERNAME` | Bird Buddy account email |
| `--password` | Env `PASSWORD` | Bird Buddy account password |
| `--download-dir` | `./downloads` | Root directory for downloaded media |
| `--db-path` | `./birdbuddy_downloader.db` | Path to SQLite de-duplication database |
| `--dir-template` | `{feeder_name}/{species_name}` | Output subdirectory template relative to `--download-dir` |
| `--filename-template` | `{year}{month}{day}_{hour}{minute}{second}_{media_id_short}.{ext}` | Output filename template |
| `--buffer-hours` | `2.0` | Hours before latest downloaded detection to start fetching feed items |
| `--db-retention-days` | `14` | Days to retain records in database before cleanup (0 to disable) |
| `--min-bird-confidence` | `0.25` | Minimum detection confidence threshold to count as a bird match |
| `--model-path` | `models/yolo26l.onnx` | Path to ONNX object detection model for bird identification |
| `--no-detect` | `False` | Skip bird detection likelihood scoring on downloaded images |
| `--no-xmp` | `False` | Do not write `<file>.xmp` metadata sidecars (or `NO_XMP` env var) |
| `--full-sync` | `False` | Bypass incremental cutoff and perform a full feed sync |
| `--interval` | `0` | Polling interval in seconds (0 = single run) |
| `--max-pages` | `0` | Max feed pages to fetch (0 = unlimited) |
| `--no-images` | `False` | Skip downloading `.jpg` files |
| `--no-videos` | `False` | Skip downloading `.mp4` files |
| `--feeder-filter` | `None` | Case-insensitive substring filter for feeder names |
| `--dry-run` | `False` | Preview downloads without writing files or mutating DB |
| `--info` | `False` | Print feeder status, battery level, species count report |
| `--json` | `False` | Output `--info` as raw JSON |
| `--web-port` | `8080` | Port for embedded web status dashboard (or `WEB_PORT` env var) |
| `--web-host` | `0.0.0.0` | Host to bind embedded web dashboard (or `WEB_HOST` env var) |
| `--web-public-url` | `None` | Public HTTPS URL (or `WEB_PUBLIC_URL`); enables passkeys and Secure cookies |
| `--reset-password` | `None` | Reset USERNAME's web password and exit (prompts on a TTY, else prints a single-use password) |
| `--no-web` | `False` | Disable embedded web status dashboard |
| `-v`, `--verbose` | `False` | Enable debug logging |

---

## 6. Testing & Validation Checklist for Agents

When making code edits or refactoring, verify the following:

1. **Syntax, Imports, Unit Tests & Black Formatting**:
   ```bash
   ./venv/bin/black --check .
   ./venv/bin/python3 -m unittest discover -s tests
   ./venv/bin/python3 -c "import downloader, auth; print('OK')"
   ```
2. **Dry Run & Incremental Cutoff**:
   ```bash
   ./venv/bin/python3 downloader.py --dry-run --max-pages 5
   ```
3. **Detection Grouping Check**:
   ```bash
   ./venv/bin/python3 downloader.py --dry-run --full-sync --max-pages 1 --dir-template="{feeder_name}/{species_name}/{date}_{detection_id_short}" --filename-template="{detection_id_short}_{id_short}.{ext}"
   ```
4. **Info & Account Metrics**:
   ```bash
   ./venv/bin/python3 downloader.py --info
   ./venv/bin/python3 downloader.py --info --json
   ```
5. **Git Branching & Pre-Commit Hook**:
   Always create a dedicated feature branch for new work. The pre-commit hook runs `leaktk` and `black --check .` before allowing any commit to proceed.

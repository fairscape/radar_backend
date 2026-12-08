# Deploying RADAR on your own machine

RADAR is two repositories, deployed together from the same branch name:

- **radar_backend** (this one): FastAPI + SQLite, the scans, scoring and
  topic mapping. Listens on `127.0.0.1:8000`.
- **radar_frontend**: a static single-page app, built once into `dist/`.

A reverse proxy serves `dist/` and forwards `/api/*` to the backend, so
the browser talks to one origin. This guide covers those three pieces on
one Linux machine. It does not cover what the live site adds on top of
them -- the Cloudflare tunnel and Access sign-in, the R2 backups and the
cron entries in `deploy/` -- none of which RADAR needs to run.

## What you need

| | |
|---|---|
| OS | Linux (tested on Ubuntu 22.04) |
| Python | 3.12 (`researcher-profiles` needs >= 3.12; scispacy 0.6.2 has no 3.13 wheels) |
| Node | 18 or newer (tested on 22) |
| Ollama | running locally, with `ollama pull mxbai-embed-large` |
| Disk | about 15 GB: Python environment ~8 GB, models and UMLS data ~4 GB |
| GPU | optional. NVIDIA with CUDA 12.4 makes the reranker and PDF parsing faster; everything runs on CPU |
| Reverse proxy | Caddy 2 (example in `deploy/Caddyfile.local`) or nginx |

Ollama provides the `mxbai-embed-large` embeddings that map UMLS
concepts, PDF content and Claude-generated research topics to OpenAlex
topics. Vault chat can also use an Ollama chat model; it is optional.

**OpenAlex now asks for an API key.** Since 2026-10-14, paging through
results without one returns 401 and the daily allowance is small. RADAR
does not send a key yet, so scans on a fresh machine can come back with
few or no papers. This is a known open issue.

## 1. Backend

```sh
git clone -b release-2026-10 https://github.com/fairscape/radar_backend.git
cd radar_backend
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-py312.txt \
    --extra-index-url https://download.pytorch.org/whl/cu124
pip install -e . --no-deps
```

`requirements-py312.txt` is the exact environment the live site runs.
Without an NVIDIA GPU, change its `torch==2.6.0+cu124` line to
`torch==2.6.0` and use `--extra-index-url https://download.pytorch.org/whl/cpu`.

Run every Python command below with `PYTHONNOUSERSITE=1` if your account
has packages under `~/.local/lib/python3.12`: an old torch there is
imported ahead of the environment's and breaks model loading.

### Configuration

Settings come from environment variables and `.env` in the directory
you start the backend from. `.env` is not in the repository; start from
the live site's settings, which make RADAR behave as the site does
(UMLS topics on, MedCPT reranking of scan results with seed titles and
abstracts as its query, no nightly scans):

```sh
cp deploy/env.example .env
```

and change the values that belong to the live machine -- where data
goes, who you are, and your hardware:

```sh
RADAR_DB_PATH=data/radar.db            # a local disk, see below
RADAR_VAULT_DIR=data/vault             # uploaded PDFs
RADAR_CHROMA_DIR=data/chroma           # Vault chat's vector index
RADAR_DEFAULT_MAILTO=you@your.org      # OpenAlex contact for users created later
RADAR_REQUIRE_AUTH=false               # single user, see "Users" below
RADAR_RERANKER_DEVICE=cuda             # or cpu without an NVIDIA GPU
```

Everything RADAR stores is then under `data/` (the UMLS data and topic
index go in `data/umls_cache/`), and logs in `logs/`. Settle the paths
before the first upload: the database records each PDF under the vault
path it was saved with, so moving the vault later loses them. Keep the
database on a local disk: on NFS RADAR falls back to SQLite's slower
rollback journal, because WAL is not safe there. `.env.example` documents
every key.

Models download on first use. To keep them off a small home directory:

```sh
export HF_HOME=/big/disk/radar-cache/huggingface    # SPECTER2, MedCPT
```

With `RADAR_UMLS_ENABLED=true` the backend loads the UMLS linker before
it opens its port, so **the first start downloads the UMLS knowledge
base (~2 GB) into `RADAR_UMLS_CACHE_DIR/datasets` and does not answer
until that is done** -- about seven minutes on a fresh machine. Later
starts still load the models and linker before answering: one to four
minutes depending on the machine's load. Watch the backend's output for
the progress bars.

### The OpenAlex topic index

Mapping UMLS concepts, PDF content and research topics onto OpenAlex
topics needs a prebuilt index of all ~4,500 topics in
`RADAR_UMLS_CACHE_DIR`:

```
data/umls_cache/openalex_topics.json
data/umls_cache/openalex_topic_embeddings.npz
```

UMLS concepts are mapped against a second, *rich* index (each topic's name,
description and keywords), which needs building once:
`scripts/build_topic_index.py --rich --output-dir data/umls_cache`
(about 23 OpenAlex calls, then one embedding per topic). Without it the
backend runs but maps no new UMLS concepts, and `/api/health` reports
`"umls_topic_index": "unusable"`. How the UMLS topics are found and chosen:
[docs/UMLS_TOPICS.md](docs/UMLS_TOPICS.md).

Ask the RADAR maintainers for `radar-openalex-topic-index.tar.gz`
(17 MB) and unpack it in the backend directory:
`mkdir -p data && tar xzf radar-openalex-topic-index.tar.gz -C data`.
`scripts/build_topic_index.py` can rebuild them, but it pages through
OpenAlex (see the API key note above), and it must be run with
`--embedding-model mxbai-embed-large`: its default embedder produces
768-dimension vectors where queries use 1024, which silently breaks the
mapping. Without the index RADAR still runs; those topic suggestions are
just missing.

### Database and start

```sh
python -m cli.db init --db data/radar.db    # same path as RADAR_DB_PATH
python -m cli.serve                         # 127.0.0.1:8000
curl http://127.0.0.1:8000/api/health
```

The backend applies any pending migrations at every start, so upgrading
is `git pull`, then restart. A clone from before this release tracked a
`.env`; move yours out of the clone before that pull
(`mv .env ../radar.env`) and back after it, or git refuses the pull or
deletes the file. Back the database up before an upgrade
(safe while the backend runs):

```sh
python -c "import sqlite3, sys; sqlite3.connect(f'file:{sys.argv[1]}?mode=ro', uri=True).backup(sqlite3.connect(sys.argv[2]))" \
    data/radar.db data/radar.db.bak-$(date +%Y%m%d)
```

Upgrading a database from before migration 0029 turns every uploaded
PDF into its uploader's own copy of the paper (`local:upload:...`).
An upload whose text the database holds keeps its text, vectors, topics
and the interests built on it unchanged. Any other upload of the same
paper by another user, or a different file of it, is read again from
that user's own file by the backend's 15-minute background sweep (on
unless `RADAR_SCHEDULER_ENABLED=false`; 20 papers per sweep). Its
interests are refitted at their next scan. If that file is missing or
cannot be read, the paper is scored on its OpenAlex metadata until the
user uploads the PDF again. Interest terms and topics that another user's
interest generated from an uploader's text before the upgrade are kept.

Keep it running with whatever you use for services (systemd, tmux,
supervisord). `deploy/start_backend.sh` and `deploy/radar.sh` are the
live site's versions, with its paths.

## 2. Frontend

```sh
git clone -b release-2026-10 https://github.com/fairscape/radar_frontend.git
cd radar_frontend
npm ci
npm run build          # -> dist/
```

The production build calls `/api/...` on its own origin
(`.env.production` leaves `VITE_API_BASE_URL` empty), so it needs the
proxy below; nothing about the backend's address is baked in.

## 3. Reverse proxy

With Caddy, edit the `root` line of `deploy/Caddyfile.local` to point at
`radar_frontend/dist`, then:

```sh
caddy run --config deploy/Caddyfile.local --adapter caddyfile
```

and open <http://127.0.0.1:8080>. With nginx the same thing is:

```nginx
server {
    listen 127.0.0.1:8080;
    root /path/to/radar_frontend/dist;
    client_max_body_size 200m;                  # PDF uploads
    location /api/ {
        proxy_pass http://127.0.0.1:8000;
        proxy_set_header X-User-Email "";      # see "Users"
        proxy_read_timeout 600s;                # trial scans run for minutes
        proxy_send_timeout 600s;
    }
    location / { try_files $uri /index.html; }
}
```

Both bind to loopback. To reach RADAR from other machines, change the
bind address deliberately and put TLS in front.

For a quick look without a proxy, `npm run dev` in `radar_frontend`
serves on <http://localhost:5173> and forwards `/api` to
`localhost:8000`.

## Users

Two ways to know who is asking:

- **Sign-in buttons** (the live site since 2026-11): Google and/or
  Prosopia. Set `BIOXPLORER_GOOGLE_CLIENT_ID` and `_SECRET` (and/or
  `BIOXPLORER_PROSOPIA_CLIENT_SECRET`), `BIOXPLORER_OIDC_REDIRECT_URI`
  (`https://<host>/auth/login/callback`, registered with each provider),
  `BIOXPLORER_SESSION_SECRET` (32+ random characters, e.g.
  `python -c "import secrets; print(secrets.token_urlsafe(48))"`) and,
  behind https, `BIOXPLORER_COOKIE_SECURE=true`. Route `/auth/*` to the
  backend as `deploy/Caddyfile` does. The backend then reads a signed
  session cookie and ignores `X-User-Email` entirely. Anyone with a
  verified email at a provider can sign in; the account is that address.
  With `BIOXPLORER_GUEST_ENABLED=true` the sign-in page also offers
  **Try without signing in**: `POST /auth/guest` opens an anonymous account
  in the same cookie, limited to `BIOXPLORER_GUEST_MAX_UPLOADS` PDFs,
  `_MAX_SCANS` scans and `_MAX_IMPORTS` researcher imports, with no
  scheduled scans, year-range backfills or chat. It is deleted with
  everything in it after `BIOXPLORER_GUEST_HOURS` (hourly while the API
  runs, or `python -m rag_lib.api.guest purge`). At most
  `BIOXPLORER_GUEST_MAX_PER_DAY` are opened per day. The sandbox needs only
  `BIOXPLORER_SESSION_SECRET`, so it also works without any provider.
  Without a provider, also list the site's own address in
  `RADAR_CORS_ORIGINS` (e.g. `["https://example.org"]`): writes are accepted
  only from the site's own origins, which are otherwise taken from
  `BIOXPLORER_OIDC_REDIRECT_URI`, and "Start a guest session" is refused
  as cross-site.
- **The `X-User-Email` header**, with nothing checked behind it:

- **One user** (the default here): `RADAR_REQUIRE_AUTH=false` and a proxy
  that removes any `X-User-Email` a client sends. Every request is the
  built-in default user.
- **Several users**: put a proxy that signs people in (OAuth2 Proxy,
  your SSO, Cloudflare Access as the live site did until 2026-11) in front, have it
  set `X-User-Email` to the signed-in address, set
  `RADAR_REQUIRE_AUTH=true` and `RADAR_TRUST_EMAIL_HEADER=true` (without
  it the backend refuses to start: a sign-in setup whose client secret
  went missing must not quietly trust the header), and make sure nothing but that proxy can
  reach port 8000 or 8080. Anyone who can reach them directly can claim
  any address -- including other accounts on a shared machine, since
  loopback is open to every local user.

## Check that it works

1. `curl http://127.0.0.1:8080/api/health` answers with the version.
2. In single-user mode you are the built-in `demo@example.com`, whose
   OpenAlex contact address is that too (`RADAR_DEFAULT_MAILTO` only
   applies to users created later). Set your own under **Settings ->
   Contact email for OpenAlex** before the first scan.
3. In the browser, **New interest**: add a few seed papers (upload PDFs,
   pick works from an ORCID, or import a Prosopia profile by its URL),
   let step 3 suggest topics, run the trial scan in step 4, save.
   Concept extraction in step 3 took about a minute per PDF here.
4. The feed fills once the first scan finishes (**Scans** shows it).

## Known issues in this release

- OpenAlex API key not supported yet (above).
- Vault chat scoped to one interest misses papers that belong to several
  interests (`tests/test_rag_retriever.py`).
- The test suite has 8 known failures; run it with
  `PYTHONNOUSERSITE=1 python -m pytest tests`.

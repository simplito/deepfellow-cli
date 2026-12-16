# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

## [0.44.0] - 2026-12-16

### Added

- `server update` and `deepfellow update` upgrade the bundled services to the CLI's versions, backed up and checked; `--skip-service-upgrade` skips it
- A reinstall upgrades the bundled services holding data before rewriting `compose.yaml`
- An interrupted upgrade of the bundled services continues on the next update; `RESTORE.txt` says how to undo it
- `server config set` asks before a graph embedding change; `--allow-graph-embedding-change` skips it

### Changed

- `server update` and `deepfellow update` take an install still on MongoDB to a version newer than 0.43 through the newest 0.43 release
- Bundled FalkorDB is 4.22.6
- `ti install` and `ti update` use DeepFellow Threat Intelligence v0.2.0
- `server install` refuses to start the bundled services on Docker volumes kept by `server uninstall`
- A reinstall writes the Knowledge Graph's embedding model and size from `config.json` to `.env`

### Fixed

- A reinstall no longer starts Qdrant 1.19 on older Qdrant data

### Removed

- `server database migrate` and `server database check`: `server update` moves an install still on MongoDB to PostgreSQL
- `server update` no longer moves MongoDB off its root account, nor offers to move the data on 0.42

## [0.43.0] - 2026-12-09

### Added

- `ti workflows` lists, shows, adds, updates and removes DeepFellow Threat Intelligence workflows, using the API keys from the `ti install` `.env`; `remove` asks first and needs `--force` when non-interactive (`--yes` doesn't answer it)
- `ti connect` connects DeepFellow Server to DeepFellow Threat Intelligence: it saves the TI address, API key and the input and output workflows in the Server config and turns on the TI guards. `--input-workflow` and `--output-workflow` pick the workflows; `--ti-url` sets the address when the Server does not reach TI on the shared Docker network; without it, the command warns when no Server container is on that network. It also warns that the Server blocks the requests the TI guards check while TI is down, unless `ti_fail_open` is `"true"`; `ti stop`, `ti uninstall` and `ti prune` repeat this warning
- `ti disconnect` turns off the TI guards, the file guard too, and removes the TI settings from the Server config
- End-to-end test of `server update` moving a MongoDB install to PostgreSQL on real Docker (`just test-e2e`), run before each release (`RELEASE.md`)
- PostgreSQL TLS settings (`DF_POSTGRES_SSLMODE`, `DF_POSTGRES_SSLROOTCERT`) passed to the server and Nightshift

### Changed

- Server commands in `--non-interactive` mode without a valid login say how to log in with `server login` instead of asking for a value in args

### Fixed

- `server update` that moves an install older than 0.42 to PostgreSQL keeps 0.42, the last version that runs on MongoDB, for `server database rollback`, and goes back to 0.42 when the move fails after it prepared the MongoDB data; the older version misreads that data

## [0.42.0] - 2026-12-02

### Added

- `server update` moves an install still on MongoDB to PostgreSQL when the new version runs on PostgreSQL only (0.43 on), after a pre-flight check and a confirmation (`--migrate-database` when non-interactive, `--snapshot-dir` for where the snapshot goes); `deepfellow update` does the same and takes the same options
- `server update` to a version that can move the data but still runs on MongoDB (0.42) says MongoDB is deprecated and offers the move right after the update (default No; `--yes` doesn't answer it, non-interactive it moves the data only with `--migrate-database`)
- `server database check` tells whether a MongoDB install is ready to move to PostgreSQL: the server image, free disk space for the snapshot, and a dry run in a temporary PostgreSQL; changes nothing and exits non-zero on problems
- `server database migrate` moves the data on the installed version, or retries a move `server update` started (snapshot, dry run, cutover)
- `server database rollback` goes back to MongoDB and the version that ran on it
- `server database status` shows the database in use and what is kept for a rollback
- `server database cleanup` removes the MongoDB data, snapshot and settings kept for a rollback, and the reports of failed migrations
- `--wipe-postgres` on `server update` and `server database migrate`, to migrate again after a rollback without being asked
- `--skip-unmappable` and `--allow-drift` on `server update` and `deepfellow update`, so the move to PostgreSQL can go ahead when the dry run finds data it can't map or MongoDB changed since the snapshot
- That move asks whether to add a local PostgreSQL or use an existing external one (`--postgres-*` options on `server update`, `deepfellow update` and `server database migrate`), and checks the external one before stopping the server
- `--postgres-*` options on `server install`, for a local or external PostgreSQL
- `--postgres-port/-username/-password` options on `suite install`
- `ti` command group installs and manages DeepFellow Threat Intelligence (v0.1.0); `deepfellow prune` and `cli uninstall --prune` remove it too
- `server install` gives the server the OTLP/HTTP url of the OTel collector, so it can forward telemetry of other applications (e.g. DeepFellow Workspace). The local collector is set automatically; for an external one pass `--otel-collector-http-url` or answer the prompt
- The local OTel collector tags forwarded telemetry with the project that sent it (`df.project.id`)

### Changed

- **Breaking:** `server install` and `suite install` install new DeepFellow Servers on PostgreSQL; existing MongoDB installs keep working
- Reinstalling over an install still on MongoDB stops and points to `server database migrate`, optional until `server update` moves the data in 0.43
- `RELEASE.md`: the tag goes on the release merge commit by its SHA, the release MR has one commit, and the release stops when `main` moves before the merge
- The local OTel collector no longer overwrites `environment` and `service.version` with hardcoded values
- Existing installations keep their collector configuration until `server install` is run again

### Fixed

- `suite install` gives Workspace the Server URL without `/v1`, so creating a Knowledge Base no longer fails with 405
- `workspace install --df-server-url` help and `workspace env info` describe the URL without `/v1`
- Reinstalling the server offers the stored FalkorDB host, port and password as defaults and keeps the stored username

### Removed

- The `--mongodb-*` options of `server install` and `suite install`

## [0.41.0] - 2026-11-25

### Changed

- The OpenSpec skills (`openspec-*`) are regenerated with `openspec update` from OpenSpec 2.1.0 instead of 1.15.0. They live in `.agents/skills/`; `.claude/skills/openspec-*` are links to them. The `/opsx:*` commands are gone — use the matching skill (`/opsx:propose` becomes `/openspec-propose`). `openspec/config.yaml` records `skillsScope: project`, so `openspec update` keeps the skills in the repo without asking.
- The local OTel collector is now 0.163.2
- **Breaking:** Elasticsearch export writes to the data streams `traces-generic.otel-default`, `metrics-generic.otel-default` and `logs-generic.otel-default`; traces no longer go to your traces index
- **Breaking:** Elasticsearch export uses the OTel document format
- Metrics are now exported to Elasticsearch
- `server install` no longer asks for a traces index when configuring Elasticsearch export
- Existing installations keep their collector and its configuration until `server install` is run again

## [0.40.0] - 2026-11-18

### Added

- `suite install` also installs DeepFellow Workspace as its last step, configurable with `--workspace-*` options
- `--local-image` on `workspace install` and `workspace update` runs a locally built Workspace image without pulling it

### Changed
- Install and update no longer use the `latest` image tag
- Without `--image` pin the newest release compatible with the CLI
- Update pins an installation still on `latest` to a concrete version
- `DF_INFRA_IMAGE` and `DF_SERVER_IMAGE` are checked like `--image`, so `:latest` is refused
- `--local-image` requires an explicit tag; the error names the component and the flags of the command used (e.g. `--infra-local-image` in `suite install`)
- `update --tag` always pulls the image, like `--image`
- `server install` and `suite install` with the Knowledge Graph enabled also set its models: they ask for the ingestion and ontology discovery LLMs (default `gemma4:e4b`, the model `suite install` installs) and reuse the vector DB's embedding model and size; with sparse embeddings, which the Knowledge Graph can't use, they ask for a dense embedding model instead (default `mxbai-embed-large`)
- `suite install` with the Knowledge Graph enabled also installs the `gliner` entity extractor on Infra

## [0.39.0] - 2026-11-12

### Added

- `deepfellow prune` also removes DeepFellow Workspace (containers, volumes and the Server webhook)
- `workspace install` and `workspace uninstall` set up and remove DeepFellow Workspace with its own Mongo and Redis; the organization and project ids and the small model are picked from DeepFellow Server when it supports it
- `workspace install` asks for the address Workspace is opened at and warns when it is `http://` on a host other than localhost, where browsers block copying and adding attachments; for an `https://` address it trusts the reverse proxy and accepts other trusted origins with `--trusted-origins`
- `workspace install` with a public `https://` address sets up DeepFellow Server notifications for Workspace (needs an organization admin login); without one it says that indexing files in Workspace will not be fully working
- `workspace prune` removes Workspace with its containers, Mongo and Redis volumes, its directory with secrets and the DeepFellow Server webhook
- `workspace install` with a public `https://` address sets up DeepFellow Server notifications for Workspace (needs an organization admin login); without one it says that indexing files in Workspace will not be fully working; `--no-server-webhook` skips this step
- `workspace start`, `stop`, `restart`, `status` and `logs` manage a running DeepFellow Workspace;
- `workspace start` and `workspace restart` recreate a missing Docker network and ask before going on when DeepFellow Server, local or at its configured URL, is not running
- `workspace install` adds the root user to an existing Workspace Mongo created without a password, so reinstalling over an older Workspace keeps its data
- `workspace update` moves Workspace to the version pinned in the CLI (or `--image`/`--tag`), keeping its secrets and settings
- `workspace update` asks before changing the Mongo major version, which may not start on existing data
- `workspace env info` and `workspace env set` show and change Workspace settings; secrets are hidden unless `--secret`
- `workspace env set` switches Mongo and Redis between the bundled and an external one
- `workspace info` shows a summary of the Workspace installation
- Install progress shows the downloaded and total size, transfer speed and time remaining when Infra reports download bytes
- `suite install` names the detected NVIDIA GPU and its VRAM next to the VRAM estimate
- `--skip-version-check` on install and update commands, for development
- New Infra and Server installs trust the DeepFellow internal CA from `~/.deepfellow/ca` alongside public CAs; `infra update` and `server update` refresh it

### Changed
- **Breaking:** the built-in install template `workspace` is renamed to `suite` (`--template suite` in `suite install`, `infra install` and `server install`); `--template workspace` no longer works and a `suite install` interrupted on an earlier version cannot be resumed - run it again
- Self-signed certificates from `infra ssl-on` and `server ssl-on` are also valid for `::1`
- Install and update pick the newest Infra and Server release compatible with the CLI
- Unsupported or unversioned images (no tag, `latest`, digest only) are refused before any change
- Update refuses to downgrade Infra or Server newer than the CLI supports
- Install and update stop instead of falling back to `latest` when the registry is unreachable
- `deepfellow version` shows the running Infra and Server versions; `--version` shows the CLI only
- `RELEASE.md` tells to update the version in `uv.lock` together with `pyproject.toml`

## [0.38.0] - 2026-11-04

### Added
- `infra info --server-key` prints only the key to pass to `server install --infra-api-key`, for use in scripts
- `infra service install` names the image being pulled once Infra reports it
- The CLI says when a newer version is available; `DF_NO_UPDATE_CHECK=1` turns it off
- `server create-admin` offers to log in the new admin right away, so later commands do not ask for the email and password again

### Changed
- `infra info` and `infra env info` say which key to use for `server install --infra-api-key` and what the other keys are for
- `changelog-check` also runs on `main` and fails when a merge puts an entry under a released version.
- Admin and user passwords are checked with the server's rule: at least 10 characters with an uppercase letter, a lowercase letter, a digit and one character that is not a letter or digit
- MR templates (`feature`, `bug`): the `## Relates` hint no longer gives a work-item example, which the Plane bot took for a real reference (DFCLI-208)

### Fixed
- `infra start` no longer reports Infra as stopped when its state cannot be read
- `server create-admin` and `server uninstall` handle a failed login or an unwritable config file with a warning instead of failing
- Clearer messages when a password or username is rejected
- `infra start`, `restart` and `update` wait for Infra to pull service images instead of failing with `unhealthy`, and report every minute that they are still waiting
- `server install` sets the local server as the default for `server organization`/`project` commands unless one is already configured; reinstalling on another port or address updates it, and `server uninstall` clears it
- `server create-admin`, `server install` and `suite install` accept emails on internal domains (e.g. `.local`) and work without DNS access
- `server login` accepts any password the server accepts, e.g. one containing `/`
- Emails, usernames and passwords with a trailing newline are rejected

## [0.37.0] - 2026-10-28

### Added
- `/opsx:sync` command and `openspec-sync-specs` skill (OpenSpec 1.15.0) sync delta specs from a change into the main specs without archiving it

### Changed
- Tests are split into `unit`, `integration`, `smoke` and `e2e` folders, with matching `just test-*` commands
- OpenSpec commands and skills (`/opsx:*`, `openspec-*`) regenerated with OpenSpec 1.15.0; their MIT notice is in `THIRD_PARTY.md`
- `server install` sets up Milvus 2.6.25, etcd 3.5.34, SeaweedFS 4.48, Qdrant 1.19.2 and MongoDB 8.2.12; existing installs keep their versions unless reinstalled
- `infra ssl-on` and `server ssl-on` ask for the public https URL and issue the self-signed certificate for its host
- `infra service install --spec` help says the fields depend on the service and shows the `url` example for `ollama-external`; README explains how to connect Ollama running on the host
- README quickstart installs the same models as `suite install` (`gemma4:e4b`, `mxbai-embed-large`) and lists `gemma3:1b` as a lightweight option

### Removed
- Outdated `docs/INSTALL.md`; installation is documented in `README.md`

### Fixed
- `install.sh` on an externally managed Python (e.g. Homebrew) installs the CLI into a dedicated venv at `~/.deepfellow/cli-venv`, linked into `~/.local/bin`, instead of offering `--break-system-packages`; `deepfellow cli uninstall` removes the venv
- Milvus installs start up to a minute faster
- FalkorDB no longer crashes on restart once the knowledge graph holds embeddings: `server install` sets up FalkorDB 4.22.2 (existing installs: reinstall)
- `server install` can migrate legacy MinIO-backed Milvus data to SeaweedFS again
- `ssl-on` keeps Server and Infra on their ports and startup flags, and stores the https URL in `config.json`
- `infra ssl-on` no longer fails to copy the generated certificate out of the Infra container
- `ssl-on` reports a missing install instead of saying the service is not running
- Security: `ssl-on` stores the SSL key readable by its owner only, also when you pass your own key
- Running the unit tests no longer deletes or creates files in the local `~/.deepfellow` directory

## [0.36.0] - 2026-10-21

### Added
- `changelog-check` CI job needs an `[Unreleased]` entry (skip: `[skip changelog-check]` in MR title).
- `--bind-address` (`--server-bind-address`/`--infra-bind-address` in `suite install`) publishes the API port on one address only
- `deepfellow suite install` now prints the estimated VRAM of the models its template installs before it asks for anything, so you can stop before a long install on a GPU that is too small. The figures cover model weights only; the context window and runtime overhead come on top.
- `deepfellow server install` now warns when it sets up a local Qdrant: Qdrant keeps its index in memory and can stop responding once the data grows past about 5 GB, so it is not suited for large data volumes. The warning suggests Milvus (`--vectordb-type milvus`) instead.

### Changed
- `infra connect`/`disconnect` help now calls the network a Mesh
- `server env set DF_RABBITMQ_*` no longer writes `.env` when the server manages RabbitMQ settings; use `server config set`
- CLI commands reach the local Server and Infra at their bind address instead of `localhost`
- `--yes` now applies to every yes/no question, including `server * delete` and `server project archive`

### Fixed
- `server install` publishes MongoDB and `--dev` ports on 127.0.0.1 only; undo with `server env set INTERNAL_BIND_ADDRESS ""`

## [0.35.0] - 2026-10-15

### Added
- `infra model update`/`versions` and `infra service update`/`versions`
- `server nightshift` commands to configure and inspect the Nightshift worker
- `infra model install --spec` for a model's install configuration
- `suite install --allow-rootful`
- `suite install` and `infra install --template workspace` also install Doc Chunker and faster-whisper

### Changed
- `server install` and `suite install` always set up RabbitMQ and Nightshift; `server update` adds them to older installs
- `server status`/`restart`/`update`/`logs` also cover Nightshift
- `config get`/`set` print `key: value` lines instead of raw JSON
- `suite install` no longer installs `qwen3.5:4b`

### Fixed
- Secret and `.env` files are created with owner-only permissions
- Root MongoDB installs are moved to a least-privilege account
- Rootful Docker warning also covers `DOCKER_HOST`
- `server update` and `infra update` say "already up to date" instead of re-pulling

## [0.34.1] - 2026-09-25

### Added
- `infra model list <service_name>` lists a service's models
- `server project create`/`update` accept `--webhook-url` and `--webhook-secret`
- `suite install --template <name>`

### Changed
- `infra install` prompts use readable names instead of `DF_*` variables

### Fixed
- `.env` values with backslashes, quotes or newlines are no longer corrupted
- `infra`/`server` commands check up front that Docker is usable
- `suite install` runs the template's `post_start_actions`
- Command groups without a subcommand show `--help` instead of an error

## [0.34.0] - 2026-09-16

### Fixed
- `suite install` and `server install --template` no longer crash with `TypeError` against servers that return `webhook_url`

## [0.33.0] - 2026-09-11

### Added
- `server toolbox` and `server tool` commands
- `suite install --resume` continues an interrupted run

### Changed
- Milvus object storage uses SeaweedFS instead of MinIO; existing installs are offered a migration
- `suite install` and `--template` installs ask all prompts up front

### Fixed
- Milvus installs no longer fail on the removed MinIO image
- `suite install --resume` repairs deleted directories and stopped containers
- `infra service install` and `infra model install` retry while an earlier install is running

## [0.32.0] - 2026-09-01

### Added
- `infra mcp` commands to manage MCP servers on Infra
- `server project update`
- More `suite install` flags and `DF_SERVER_ADMIN_*` variables for scripted installs

### Changed
- **Breaking:** Knowledge Graph uses FalkorDB instead of Neo4j; `--neo4j-*` options became `--falkordb-*`

### Fixed
- Install commands show real backend errors and an activity indicator
- `infra service install` skips an already installed service
- `infra install --template` no longer overrides explicit CLI flags
- `server install` no longer fails with "Invalid DF_PLUGINS_SETUP" on reinstall

## [0.31.0] - 2026-08-06

### Added
- `--template` for `infra install` and `server install`
- `suite install` provisions a complete workspace in one run
- `infra service fields` and prompts or `--set` for required service fields
- `infra config` and `server config` commands, `server login --token`
- `deepfellow prune` and `deepfellow --version`
- Live progress bar for service and model installs

### Changed
- **Breaking:** `--server` renamed to `--url`
- `infra connect` prompts for the mesh key instead of taking it as an argument

### Fixed
- `infra install` and `server install` no longer leave an orphaned Docker network or crash on failures
- `cli update` exits 0 after a successful upgrade

## [0.8.0] - 2026-06-19

### Added
- `infra restart`, `server restart`, `otel logs` and `deepfellow uninstall`
- `env set` offers to restart the stack
- `server install`/`update` pick the newest semver image instead of `:latest`
- Dense or sparse embedding choice; `DF_MONGO_PORT`; `install.sh --dev`

### Changed
- `server install` sets up MongoDB and the vector database locally by default
- Timeout for connecting Infras raised to 60 seconds

## [0.7.0] - 2026-06-11

### Added
- `infra service list` shows installed service backends

### Changed
- `server install` and `server opentelemetry` default to `DF_OTEL_EXPORTER_OTLP_ENDPOINT` as the OTel URL

### Fixed
- `server uninstall` and `infra uninstall` handle Docker-owned directories by offering a `sudo rm -rf` retry
- `server` container now receives `DF_PLUGINS_SETUP` and `DF_LOG_LEVEL`
- `server install --otel-local` installs the local OTel collector non-interactively

## [0.6.0] - 2026-06-10

### Added
- `server install` and `server reconfigure` ask whether the local OTel collector exports to Elasticsearch (default: No)

### Changed
- CLI runs on Typer 0.26.x (previously pinned to 0.16.x)

### Fixed
- `server env info` shows variable names with the `DF_` prefix

## [0.5.0] - 2026-06-03

### Added
- `infra service install --api-key` for remote services that need one (e.g. `claude`)
- Known cloud services (`claude`, `google`, `openai`, `sindri`) get their install spec built automatically
- `cli update` upgrades the CLI using the detected package manager

### Changed
- Maximum password length raised from 19 to 128 characters

### Fixed
- `infra connect` verifies the mesh connection is live before reporting success

## [0.4.0] - 2026-05-28

### Added
- `infra info` and `server info` show styled output with masked secrets (`--secret` reveals) and `--doc` descriptions

### Fixed
- CLI no longer crashes on startup with Typer 0.26+
- `server reconfigure` keeps existing MongoDB admin credentials

## [0.3.1] - 2026-05-21

### Fixed
- `infra install` shows the error when `docker compose pull` fails
- `server login` no longer crashes with `KeyError` when the response lacks `refresh_token`

## [0.3.0] - 2026-05-20

### Added
- `infra prune` and `server prune` remove all containers, volumes and files

## [0.2.2] - 2026-05-19

### Fixed
- Release process

## [0.2.1] - 2026-05-19

### Added
- `install --directory` sets the storage path automatically
- Random credentials for the metrics endpoint, default MongoDB and default Milvus
- `server install` keeps OTel settings between runs
- Rootless Docker is recommended for Infra installs
- Health check for the Qdrant container

### Changed
- Docker ports are bound to localhost only
- Server login refreshes the token automatically
- Minimum password length is 10 characters
- Consistent styling for choice prompts and vector database selection

### Fixed
- `--non-interactive` for `server` and `infra` Civitai/Hugging Face keys
- MongoDB compatibility on some systems and overly wide database permissions
- Outdated Docker Compose service names

## [0.2.0]

### Added
- Qdrant as the default vector database
- `infra status` and `server status` show container status and resource usage
- `--non-interactive` flag for all commands

## [0.1.0] - 2026-01-16

### Added
- Initial release of DeepFellow CLI
- `server` commands: `install`, `start`, `stop`, `update`, `login`, `create-admin`, `password-reset`, `opentelemetry`, `project`, `organization`, `env`, `info`
- `infra` commands: `install`, `start`, `stop`, `update`, `ssl-on`, `connect`, `disconnect`, `service`, `model`, `env`, `info`
- Docker Compose, OpenTelemetry and SSL support
- `service uninstall` and `model uninstall` get `--purge` to remove files

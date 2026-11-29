import argparse
import json
import os
from pathlib import Path

from modules import paths_internal
from modules.paths_internal import data_path, extensions_builtin_dir, extensions_dir, models_path, normalized_filepath, script_path  # noqa: F401
from modules_forge.presets import PresetArch

_parser = argparse.ArgumentParser(parents=[paths_internal.parser], add_help=True)
_parser.add_argument("-f", action="store_true", help=argparse.SUPPRESS)

parser = _parser.add_argument_group(description="configs for launch_utils.py")
parser.add_argument("--update-all-extensions", action="store_true", help="launch.py argument: download updates for all extensions when starting the program")
parser.add_argument("--skip-python-version-check", action="store_true", help="launch.py argument: do not check python version")
parser.add_argument("--skip-torch-cuda-test", action="store_true", help="launch.py argument: do not check if CUDA is able to work properly")
parser.add_argument("--reinstall-xformers", action="store_true", help="launch.py argument: install the appropriate version of xformers even if you have some version already installed")
parser.add_argument("--reinstall-torch", action="store_true", help="launch.py argument: install the appropriate version of torch even if you have some version already installed")
parser.add_argument("--log-startup", action="store_true", help="launch.py argument: print a detailed log of what's happening at startup")
parser.add_argument("--skip-prepare-environment", action="store_true", help="launch.py argument: skip all environment preparation")
parser.add_argument("--skip-install", action="store_true", help="launch.py argument: skip installation of packages")
parser.add_argument("--dump-sysinfo", action="store_true", help="launch.py argument: dump limited sysinfo file (without information about extensions, options) to disk and quit")

parser = _parser.add_argument_group(description="connections")
parser.add_argument("--share", action="store_true", help="does not do anything (no public tunnel): use --listen, a reverse proxy or --ngrok")
parser.add_argument("--ngrok", type=str, help="ngrok authtoken: make the WebUI reachable through an ngrok tunnel", default=None)
parser.add_argument("--ngrok-region", type=str, help="does not do anything.", default="")
parser.add_argument("--ngrok-options", type=json.loads, help='The options to pass to ngrok in JSON format, e.g.: \'{"authtoken_from_env":true, "basic_auth":"user:password", "oauth_provider":"google", "oauth_allow_emails":"user@asdf.com"}\'', default=dict())
parser.add_argument("--enable-insecure-extension-access", action="store_true", help="enable extensions tab regardless of other options")
parser.add_argument("--listen", action="store_true", help="listen on 0.0.0.0, allowing to respond to network requests")
parser.add_argument("--port", type=int, help="server port, you need root/admin rights for ports < 1024, defaults to 7860 if available", default=None)

parser = _parser.add_argument_group(description="settings")
parser.add_argument("--ui-config-file", type=str, help="does not do anything (the Gradio UI's ui-config.json is gone: the SPA keeps form drafts in the browser and defaults come from params() and the UI presets)", default=os.path.join(data_path, "ui-config.json"))
parser.add_argument("--hide-ui-dir-config", action="store_true", help="hide directory configuration from webui", default=False)
parser.add_argument("--freeze-settings", action="store_true", help="disable editing of all settings globally", default=False)
parser.add_argument("--freeze-settings-in-sections", type=str, help='disable editing settings in specific sections of the settings page by specifying a comma-delimited list such like "saving-images,upscaling". The list of setting names can be found in the modules/shared_options.py file', default=None)
parser.add_argument("--freeze-specific-settings", type=str, help='disable editing of individual settings by specifying a comma-delimited list like "samples_save,samples_format". The list of setting names can be found in the config.json file', default=None)
parser.add_argument("--ui-settings-file", type=str, help="filename to use for ui settings", default=os.path.join(data_path, "config.json"))

parser = _parser.add_argument_group(description="server")
parser.add_argument("--auth", type=str, help='require a login for the WebUI, like "username:password"; or comma-delimit multiple like "u1:p1,u2:p2,u3:p3"', default=None)
parser.add_argument("--auth-file", type=normalized_filepath, help="file with logins in the --auth format, one or more per line", default=None)
parser.add_argument("--source-url", type=str, default=None, metavar="URL", help="where users get the source code of this server (GNU AGPL v3 section 13): set it when you run a modified copy; default: the public Remi repository (REMI_SOURCE_URL sets it when the flag is absent)")

parser = _parser.add_argument_group(description="misc")
parser.add_argument("--styles-file", type=str, action="append", help="path or wildcard path of styles files, allow multiple entries.", default=[])
parser.add_argument("--autolaunch", action="store_true", help="open the webui URL in the system's default browser upon launch", default=False)
parser.add_argument("--theme", type=str, help="the WebUI theme (light, dark or system) of browsers that have not picked one in the Appearance menu; ?__theme=light|dark|system in the URL picks one", default=None)
parser.add_argument("--use-textbox-seed", action="store_true", help="does not do anything (seed inputs take any 64-bit seed)", default=False)
parser.add_argument("--disable-console-progressbars", action="store_true", help="do not output progressbars to console", default=False)
parser.add_argument("--api", action="store_true", help="use api=True to launch the API together with the webui (use --nowebui instead for only the API)")
parser.add_argument("--api-auth", type=str, help='Set authentication for API like "username:password"; or comma-delimit multiple like "u1:p1,u2:p2,u3:p3"', default=None)
parser.add_argument("--api-no-auth-on-localhost", action="store_true", help="with --auth/--auth-file and no --api-auth: let API clients on this machine call /sdapi and extension API routes without a login, as the old WebUI did (any local program can then use the API)", default=False)
parser.add_argument("--api-log", action="store_true", help="does not do anything (API requests are not logged)")
parser.add_argument("--nowebui", action="store_true", help="use api=True to launch the API instead of the webui")
parser.add_argument("--ui-debug-mode", action="store_true", help="Don't load model to quickly launch UI")
parser.add_argument("--device-id", type=str, help="Select the default CUDA device to use (export CUDA_VISIBLE_DEVICES=0,1,etc might be needed before)", default=None)
parser.add_argument("--administrator", action="store_true", help="Administrator rights", default=False)
parser.add_argument("--cors-allow-origins", type=str, help="Allowed CORS origin(s) in the form of a comma-separated list (no spaces)", default=None)
parser.add_argument("--cors-allow-origins-regex", type=str, help="Allowed CORS origin(s) in the form of a single regular expression", default=None)
parser.add_argument("--tls-keyfile", type=str, help="Partially enables TLS, requires --tls-certfile to fully function", default=None)
parser.add_argument("--tls-certfile", type=str, help="Partially enables TLS, requires --tls-keyfile to fully function", default=None)
parser.add_argument("--disable-tls-verify", action="store_false", help="When passed, enables the use of self-signed certificates.", default=None)
parser.add_argument("--server-name", type=str, help="Sets hostname of server", default=None)
parser.add_argument("--skip-version-check", action="store_true", help="Do not check versions of torch and xformers")
parser.add_argument("--no-hashing", action="store_true", help="disable sha256 hashing of checkpoints to help loading performance", default=False)
parser.add_argument("--subpath", type=str, help="serve the WebUI under this path prefix (ASGI root_path), for a reverse proxy")
parser.add_argument("--forwarded-allow-ips", type=str, default=None, metavar="IPS", help="comma-separated addresses or networks of reverse proxies (e.g. 127.0.0.1 for one on this machine; '*' for any) whose X-Forwarded-For/-Proto name the real client; without it the connecting address is the client (failed logins are then counted per proxy)")
parser.add_argument("--add-stop-route", action="store_true", help="does not do anything")
parser.add_argument("--api-server-stop", action="store_true", help="enable server stop/restart/kill via api")
parser.add_argument("--timeout-keep-alive", type=int, default=30, help="set timeout_keep_alive for uvicorn")
parser.add_argument("--disable-all-extensions", action="store_true", help="prevent all extensions from running regardless of any other settings", default=False)
parser.add_argument("--disable-extra-extensions", action="store_true", help="prevent all extensions except built-in from running regardless of any other settings", default=False)
parser.add_argument("--unix-filenames-sanitization", action="store_true", help="allow any symbols except '/' in filenames. May conflict with your browser and file system")
parser.add_argument("--filenames-max-length", type=int, default=128, help="maximal length of filenames of saved images. If you override it, it can conflict with your file system")
parser.add_argument("--no-prompt-history", action="store_true", help="disable read prompt from last generation feature; settings this argument will not create '--data_path/params.txt' file")

# Paths
parser = _parser.add_argument_group(description="Paths")
parser.add_argument("--ckpt-dirs", type=normalized_filepath, action="append", help="Directories for Checkpoint model(s)", default=[])
parser.add_argument("--lora-dirs", type=normalized_filepath, action="append", help="Directories for LoRA(s)", default=[])
parser.add_argument("--vae-dirs", type=normalized_filepath, action="append", help="Directories for VAE model(s)", default=[])
parser.add_argument("--text-encoder-dirs", type=normalized_filepath, action="append", help="Directories for Text Encoder model(s)", default=[])
parser.add_argument("--embeddings-dir", type=normalized_filepath, help="Directory for Textual Inversion model(s)", default=os.path.join(models_path, "embeddings"))
parser.add_argument("--localizations-dir", type=normalized_filepath, help="Directory for localization file(s)", default=os.path.join(script_path, "localizations"))

parser.add_argument("--codeformer-models-path", type=normalized_filepath, help="Directory for CodeFormer model file(s)", default=os.path.join(models_path, "Codeformer"))
parser.add_argument("--gfpgan-models-path", type=normalized_filepath, help="Directory for GFPGAN model file(s)", default=os.path.join(models_path, "GFPGAN"))
parser.add_argument("--esrgan-models-path", type=normalized_filepath, help="Directory for ESRGAN model file(s)", default=os.path.join(models_path, "ESRGAN"))

# args added by. Forge
parser.add_argument("--forge-ref-a1111-home", type=Path, help="Look for models in an existing installation of Automatic1111 Webui", default=None)

# args added by. Neo
parser.add_argument("--forge-ref-comfy-home", type=Path, help="Look for models in an existing installation of ComfyUI", default=None)
parser.add_argument("--forge-ref-comfy-yaml", type=Path, help="Look for models based on ComfyUI-style YAML config", default=None)

parser = _parser.add_argument_group(description="Forge")
parser.add_argument("--adv-samplers", action="store_true", help='show the "sampler parameters" advanced settings')
# Remi: registered here (not in modules_forge/shared.py, imported late) so --help lists them
parser.add_argument("--disable-preset", nargs="+", default=[], type=str, choices=PresetArch.choices(), help="Presets to be disabled")
parser.add_argument("--sort-preset", action="store_true", help="Sort the Preset dropdown alphabetically")
parser.add_argument("--controlnet-dir", type=normalized_filepath, help="Path to directory with ControlNet models", default=os.path.join(models_path, "ControlNet"))
parser.add_argument("--controlnet-dirs", type=normalized_filepath, action="append", help="Directories for ControlNet model(s)", default=[])
parser.add_argument("--controlnet-preprocessor-models-dir", type=normalized_filepath, help="Path to directory with Annotator models", default=os.path.join(models_path, "ControlNetPreprocessor"))

pkm = parser.add_mutually_exclusive_group()
pkm.add_argument("--uv", action="store_true", help="Use the uv package manager")
pkm.add_argument("--uv-symlink", action="store_true", help="Use the uv package manager with symlink")
pkm.add_argument("--uv-local-cache", action="store_true", help="Use the uv package manager with a local cache (.uv-cache) instead of the system-wide cache")

parser = _parser.add_argument_group(description="Remi workers")
parser.add_argument("--worker-process", action="store_true", help="start an isolated, supervised inference worker subprocess (preview: the queue still runs jobs in-process)", default=False)
parser.add_argument("--worker-gpus", type=str, help='start one inference worker per listed GPU index, e.g. "0,1" (preview: the queue still runs jobs in-process)', default=None)
parser.add_argument("--worker-mlx", action="store_true", help="start the optional Apple Silicon MLX/mflux sidecar worker when available (preview: the queue still runs jobs in-process)", default=False)

parser = _parser
paths_internal.parser = parser

"""
this module defines internal paths used by program and is safe to import before dependencies are installed in launch.py
"""

import os
import shlex
import sys
from pathlib import Path

normalized_filepath = lambda filepath: str(Path(filepath).absolute())


def split_commandline_args(value: str, *, windows: bool = os.name == "nt") -> list[str]:
    """Split COMMANDLINE_ARGS the way the platform's shell would.

    POSIX ``shlex`` treats a backslash as an escape, which turns the Windows
    path ``D:\\models`` (set in webui-user.bat) into ``D:models`` and makes a
    trailing ``"D:\\data\\"`` an unclosed quote. On Windows, quotes only group
    words (they are dropped) and backslashes stay literal, as in cmd.exe."""
    if not windows:
        return shlex.split(value)
    tokens: list[str] = []
    current: list[str] = []
    in_word = in_quotes = False
    for char in value:
        if char == '"':
            in_quotes = not in_quotes
            in_word = True
        elif char.isspace() and not in_quotes:
            if in_word:
                tokens.append("".join(current))
                current, in_word = [], False
        else:
            current.append(char)
            in_word = True
    if in_word:
        tokens.append("".join(current))
    return tokens


commandline_args = os.environ.get("COMMANDLINE_ARGS", "")
sys.argv += split_commandline_args(commandline_args)

cwd = os.getcwd()
modules_path = os.path.dirname(os.path.realpath(__file__))
script_path = os.path.dirname(modules_path)

from backend.args import parser

parser.add_argument("--data-dir", type=str, default=os.path.dirname(modules_path), help="base path where all user data is stored")
parser.add_argument("--model-ref", type=str, default=None, help="base path for all models")
cmd_opts_pre, _ = parser.parse_known_args()

data_path = cmd_opts_pre.data_dir

models_path = cmd_opts_pre.model_ref or os.path.join(data_path, "models")
extensions_dir = os.path.join(data_path, "extensions")
extensions_builtin_dir = os.path.join(script_path, "extensions-builtin")
config_states_dir = os.path.join(data_path, "config_states")
default_output_dir = os.path.join(data_path, "output")

roboto_ttf_file = os.path.join(modules_path, "Roboto-Regular.ttf")

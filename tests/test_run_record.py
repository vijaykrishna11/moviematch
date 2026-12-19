"""Run records keep the command without the machine's home folder or user name."""

from pathlib import Path

import moviematch
from moviematch.eval.report import command_line

REPO = Path(moviematch.__file__).resolve().parents[2]


def test_command_line_drops_absolute_paths():
    script = str(REPO / "src" / "moviematch" / "cli.py")
    assert command_line([script, "rank", "--window", "val"]) == (
        "src/moviematch/cli.py rank --window val"
    )
    assert command_line(["/home/someone/elsewhere/tool.py", "a"]) == "tool.py a"
    assert command_line(["-m", "x"]) == "-m x"

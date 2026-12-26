"""Keep the offline editor's embedded preset and inherited options in sync with animate."""

import json
from pathlib import Path

from kimodo_mlx.actions import plan
from kimodo_mlx.cli import parser


def test_action_editor_matches_animate():
    examples = Path(__file__).resolve().parents[1] / "examples"
    html = (examples / "action-editor.html").read_text()

    def embedded(name):
        return json.loads(
            html.split(f'<script id="{name}" type="application/json">')[1].split("</script>")[0]
        )

    preset = examples / "game-actions.json"
    assert embedded("starter") == json.loads(preset.read_text())
    args = parser().parse_args(
        ["animate", "--character", "hero.glb", "--actions", str(preset), "--output", "hero-actions.glb"]
    )
    defaults = embedded("defaults")
    assert defaults and defaults == {key: getattr(args, key) for key in defaults}
    assert list(plan(args)) == [action["name"] for action in embedded("starter")]

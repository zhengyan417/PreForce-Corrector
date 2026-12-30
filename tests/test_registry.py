from pathlib import Path


def test_peg_in_hole_registration(monkeypatch, tmp_path):
    from opendm.constants.robot import RobotStateDesc
    from opendm.dataset.register import CONVERSATION_DATA, _import_registry_modules

    monkeypatch.setenv("DM05_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("DM05_MEDIA_ROOT", str(tmp_path / "videos"))
    monkeypatch.delitem(CONVERSATION_DATA, "peg_in_hole", raising=False)
    _import_registry_modules(str(Path(__file__).resolve().parents[1] / "registry"))

    spec = CONVERSATION_DATA["peg_in_hole"]
    assert Path(spec["jsonl_dir"]) == tmp_path / "train"
    assert Path(spec["image_dir"]) == tmp_path / "videos"
    assert spec["image_prompts"] == ["Head", "Left wrist", "Right wrist"]
    assert spec["state_desc"] == ([RobotStateDesc.JOINT] * 7 + [RobotStateDesc.GRIPPER]) * 2
    assert spec["fps"] == 50

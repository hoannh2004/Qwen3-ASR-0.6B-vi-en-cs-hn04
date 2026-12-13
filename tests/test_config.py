import pytest

from qwen3_asr_vi.core.config import load_config
from qwen3_asr_vi.core.paths import ROOT

CONF = ROOT / "conf/finetune.yaml"


def test_default_config_is_v3():
    cfg = load_config(CONF)
    assert isinstance(cfg["optim"]["lr"], float)   # "1e-5" (không có .0) bị YAML đọc thành chuỗi
    assert sum(cfg["data"]["mix"].values()) == pytest.approx(45.1)
    assert cfg["data"]["mix"]["vlsp"] == 0


def test_overrides():
    cfg = load_config(CONF, ["optim.epochs=2", "data.mix.vivos=5", "data.dev={}", "data.mix.cv=null"])
    assert cfg["optim"]["epochs"] == 2 and cfg["data"]["mix"]["vivos"] == 5
    assert cfg["data"]["dev"] == {} and cfg["data"]["mix"]["cv"] is None


@pytest.mark.parametrize("bad", ["optim.learning_rate=1", "nope.lr=1", "optim.lr.x=1", "optim.lr"])
def test_unknown_key_is_rejected(bad):
    with pytest.raises(SystemExit):
        load_config(CONF, [bad])

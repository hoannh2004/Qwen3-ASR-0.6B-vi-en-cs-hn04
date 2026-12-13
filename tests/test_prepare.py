import sys

from qwen3_asr_vi.core.jsonl import read_jsonl
from qwen3_asr_vi.core.text import transcript
from qwen3_asr_vi.data import prepare


def test_prepare(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    (raw / "spk1").mkdir(parents=True)
    rows = [("a", "train", "Chạy trên GPU nhé.", 2.0), ("b", "train", "Xin chào!", 2.0), ("c", "train", "quá dài", 31.0),
            ("d", "val", "deadline thứ Sáu", 1.0), ("e", "test", "xin chào", 1.0)]
    lines = ["utt_id\tsplit\tspeaker\tpath\tduration\ttext"]
    for i, (utt, split, text, dur) in enumerate(rows):
        (raw / "spk1" / f"{utt}{'.flac' if i % 2 else '.wav'}").touch()
        lines.append(f"{utt}\t{split}\tspk1\tspk1/{utt}\t{dur}\t{text}")
    (tmp_path / "t.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["prepare", "--transcripts", str(tmp_path / "t.tsv"), "--raw-dir", str(raw),
                                      "--out-dir", str(tmp_path / "asr")])
    prepare.main()
    train = read_jsonl(tmp_path / "asr/train.jsonl")
    assert [r["utt_id"] for r in train] == ["a"]   # b trùng text với test, c quá dài
    assert train[0]["text"] == "language Vietnamese<asr_text>Chạy trên GPU nhé."
    assert transcript(train[0]["text"]) == "Chạy trên GPU nhé."
    assert len(read_jsonl(tmp_path / "asr/val.jsonl")) == len(read_jsonl(tmp_path / "asr/test.jsonl")) == 1

"""Every prompt a run feeds the model ends in the release's generation prefix <｜Assistant｜><think>: the reference
check's and DSpark's prompt sets (scripts/node_reference.py prompt/prompts, THINK-CHECK), the bench's seeded prompt
and W4A8_PROMPT_IDS (single_card.prompt_ids), and the copied runtime's load_new_request. A stand-in tokenizer with
the release's chat tokens at other ids."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
BOS, USER, ASSISTANT, THINK = "<｜begin▁of▁sentence｜>", "<｜User｜>", "<｜Assistant｜>", "<think>"


def tokenizer(tmp: Path, chat: tuple[str, ...] = (USER, ASSISTANT, THINK, "</think>")) -> Path:
    from tokenizers import AddedToken, Tokenizer, models, pre_tokenizers

    special = [BOS, "<｜end▁of▁sentence｜>", "[UNK]", *chat]
    words = ["a", "the", "of", "and", "to", "is", "in", "it", "that", "for", "on", "with", "Python", "hash", "table"]
    vocab = {t: i for i, t in enumerate(special + words)}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.add_tokens([AddedToken(t, normalized=False) for t in special if t != "[UNK]"])
    tmp.mkdir(exist_ok=True)
    tok.save(str(tmp / "tokenizer.json"))
    (tmp / "tokenizer_config.json").write_text(json.dumps({"bos_token": BOS, "add_bos_token": False}))
    return tmp / "tokenizer.json"


def ref(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "scripts/node_reference.py", *args], cwd=ROOT, capture_output=True,
                          text=True, timeout=120)


def ids_of(tok: Path) -> dict[str, int]:
    from tokenizers import Tokenizer

    t = Tokenizer.from_file(str(tok))
    return {name: t.token_to_id(name) for name in (BOS, USER, ASSISTANT, THINK)}


def test_the_prompt_sets_end_in_assistant_think_and_pass_the_check(tmp_path):
    tok = tokenizer(tmp_path / "tok")
    i = ids_of(tok)
    assert ref("prompts", "--tokenizer", str(tok), "--to", str(tmp_path / "prompts.json")).returncode == 0
    prompts = json.loads((tmp_path / "prompts.json").read_text())
    assert [p["name"] for p in prompts] == ["prose", "code", "math", "json", "chat-en", "chat-zh"]
    for p in prompts:
        assert p["ids"][:2] == [i[BOS], i[USER]] and p["ids"][-2:] == [i[ASSISTANT], i[THINK]], p["name"]
    assert ref("prompt", "--tokenizer", str(tok), "--to", str(tmp_path / "prompt.json"), "--n", "300").returncode == 0
    one = json.loads((tmp_path / "prompt.json").read_text())
    assert len(one) == 300 and one[:2] == [i[BOS], i[USER]] and one[-2:] == [i[ASSISTANT], i[THINK]]
    for name, n in (("prompts.json", 6), ("prompt.json", 1)):
        done = ref("thinkcheck", "--tokenizer", str(tok), "--prompts", str(tmp_path / name))
        assert done.returncode == 0
        assert done.stdout.splitlines()[-1].startswith(f"THINK-CHECK: PASS {n} prompt(s) end in <｜Assistant｜><think> "
                                                       f"[{i[ASSISTANT]}, {i[THINK]}]")


def test_prompts_from_before_think_fail_the_check_by_name(tmp_path):
    tok = tokenizer(tmp_path / "tok")
    i = ids_of(tok)
    old = [{"name": "prose", "ids": [i[BOS], 30, 31]}, {"name": "chat-en", "ids": [i[BOS], i[USER], 30, i[ASSISTANT]]}]
    (tmp_path / "old.json").write_text(json.dumps(old))
    done = ref("thinkcheck", "--tokenizer", str(tok), "--prompts", str(tmp_path / "old.json"))
    assert done.returncode == 1
    assert done.stdout.splitlines()[-1].startswith(f"THINK-CHECK: FAIL prose ends [30, 31], chat-en ends [30, "
                                                   f"{i[ASSISTANT]}], not <｜Assistant｜><think>")


def test_a_tokenizer_without_think_cannot_frame_a_prompt(tmp_path):
    tok = tokenizer(tmp_path / "tok", chat=(USER, ASSISTANT))
    done = ref("prompts", "--tokenizer", str(tok), "--to", str(tmp_path / "prompts.json"))
    assert done.returncode != 0 and "the tokenizer has no <think> token" in done.stderr
    assert not (tmp_path / "prompts.json").exists()


def test_the_bench_prompt_ends_in_the_release_generation_prefix(tmp_path, monkeypatch):
    from superinfer.mpk.adapters.mirage import single_card as sc

    monkeypatch.delenv("W4A8_PROMPT_IDS", raising=False)
    release = sc.prompt_ids(129280, 2048)
    assert len(release) == 2048 and release[-2:] == [128804, 128821]
    assert sc.prompt_ids(129280, 2048)[:-2] == release[:-2]  # still seeded: the same on every run
    small = sc.prompt_ids(32768, 64)  # a test checkpoint's vocabulary holds neither id: the seeded ids as they were
    assert all(t < 32768 for t in small)
    (tmp_path / "ids.json").write_text(json.dumps([0] * 62 + [128804, 9]))
    monkeypatch.setenv("W4A8_PROMPT_IDS", str(tmp_path / "ids.json"))
    with pytest.raises(sc.Refused, match=r"ends \[128804, 9\], not <｜Assistant｜><think> \[128804, 128821\]"):
        sc.prompt_ids(129280, 64)
    (tmp_path / "ids.json").write_text(json.dumps([0] * 62 + [128804, 128821]))
    assert sc.prompt_ids(129280, 64)[-2:] == [128804, 128821]


def test_load_new_request_frames_the_release_prompt_without_a_system_prompt(tmp_path):
    torch = pytest.importorskip("torch")
    from transformers import PreTrainedTokenizerFast

    from superinfer.mpk.adapters.mirage.runtime.mpk import MPK

    tok = tokenizer(tmp_path / "tok")
    i = ids_of(tok)

    class Stub:  # the state load_new_request touches
        is_built, total_num_requests, device = True, 1, "cpu"
        tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(tok), bos_token=BOS)
        tokens = torch.zeros(1, 32, dtype=torch.long)
        prompt_lengths = torch.zeros(1, dtype=torch.long)

    s = Stub()
    MPK.load_new_request(s, "explain a hash table")
    n = int(s.prompt_lengths[0])
    ids = s.tokens[0, :n].tolist()
    assert ids[:2] == [i[BOS], i[USER]] and ids[-2:] == [i[ASSISTANT], i[THINK]]
    assert "Qwen" not in s.tokenizer.decode(ids)

#!/usr/bin/env python3
"""Smoke/regression tests for phonetisaurus-align Phase 1 hardening.

Usage:
    python3 test/align/test_aligner_phase1.py [path/to/phonetisaurus-align]
"""

import os
import subprocess
import sys
import tempfile
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BIN = REPO_ROOT / "phonetisaurus-align"
BIN = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else DEFAULT_BIN

TINY_DICT = (
    "casa\tk a z a\n"
    "caso\tk a z u\n"
    "gato\tg a t u\n"
)
TINY_BASE_ARGS = [
    "--seq1_del=false",
    "--seq2_del=false",
]


def run(args, cwd, expected=0):
    proc = subprocess.run(
        [str(BIN)] + args,
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    if expected is not None and proc.returncode != expected:
        raise AssertionError(
            "command failed (exit %s, expected %s): %s\nstderr:\n%s"
            % (proc.returncode, expected, " ".join(map(str, args)), proc.stderr)
        )
    return proc


def write_text(path, text):
    Path(path).write_text(text, encoding="utf-8")


def test_basic_training(tmp):
    write_text(tmp / "tiny.dic", TINY_DICT)
    out = tmp / "tiny.out"
    args = [
        "--input=tiny.dic", "--ofile=tiny.out", "--iter=3",
        "--thresh=0",
    ] + TINY_BASE_ARGS
    run(args, tmp)
    lines = out.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3, lines
    for line in lines:
        assert line.strip(), "empty alignment line"
        assert "-1" not in line.split(), "invalid label leaked into output"
        assert "}" in line, line
    # Deterministic for identical inputs and flags.
    write_text(tmp / "tiny2.out", "")
    run(args[:2] + ["--ofile=tiny2.out"] + args[3:], tmp)
    assert out.read_text(encoding="utf-8") == (tmp / "tiny2.out").read_text(
        encoding="utf-8"
    )


def test_bom_crlf_and_blank_lines(tmp):
    write_text(tmp / "tiny.dic", TINY_DICT)
    write_text(
        tmp / "bom.dic",
        "\ufeffcasa\tk a z a\r\n"
        "\r\n"
        "   \r\n"
        "caso\tk a z u\r\n"
        "gato\tg a t u\r\n",
    )
    run(
        ["--input=tiny.dic", "--ofile=tiny.out", "--iter=3", "--thresh=0"]
        + TINY_BASE_ARGS,
        tmp,
    )
    run(
        ["--input=bom.dic", "--ofile=bom.out", "--iter=3", "--thresh=0"]
        + TINY_BASE_ARGS,
        tmp,
    )
    assert (tmp / "tiny.out").read_text(encoding="utf-8") == (
        tmp / "bom.out"
    ).read_text(encoding="utf-8")


def test_malformed_inputs(tmp):
    cases = {
        "one_column.dic": "casa\n",
        "four_columns.dic": "casa\tk a z a\t1.0\textra\n",
        "bad_weight.dic": "casa\tk a z a\tnot-a-number\n",
        "zero_weight.dic": "casa\tk a z a\t0\n",
        "empty_second.dic": "casa\t\n",
        "empty_first.dic": "\tk a z a\n",
    }
    for name, content in cases.items():
        write_text(tmp / name, content)
        proc = run(
            ["--input=" + name, "--ofile=bad.out"] + TINY_BASE_ARGS,
            tmp,
            expected=1,
        )
        assert name + ":1:" in proc.stderr, proc.stderr
        assert ("Error" in proc.stderr or "expected" in proc.stderr or
                "non-empty" in proc.stderr), proc.stderr

    proc = run(
        ["--input=missing.dic", "--ofile=bad.out"] + TINY_BASE_ARGS,
        tmp,
        expected=1,
    )
    assert "missing.dic" in proc.stderr, proc.stderr


def test_early_stopping(tmp):
    write_text(tmp / "tiny.dic", TINY_DICT)
    proc = run(
        ["--input=tiny.dic", "--ofile=early.out", "--iter=10",
         "--thresh=100"] + TINY_BASE_ARGS,
        tmp,
    )
    assert "Converged after iteration 2" in proc.stderr, proc.stderr

    proc = run(
        ["--input=tiny.dic", "--ofile=full.out", "--iter=10",
         "--thresh=0"] + TINY_BASE_ARGS,
        tmp,
    )
    assert "Converged" not in proc.stderr, proc.stderr
    assert "Iteration: 10" in proc.stderr, proc.stderr


def test_seq_max_three_and_nbest(tmp):
    write_text(tmp / "tiny.dic", TINY_DICT)
    run(
        ["--input=tiny.dic", "--ofile=three.out", "--iter=1",
         "--seq1_max=3", "--seq2_max=3"] + TINY_BASE_ARGS,
        tmp,
    )
    assert len((tmp / "three.out").read_text(encoding="utf-8").splitlines()) == 3

    run(
        ["--input=tiny.dic", "--ofile=nb2.out", "--iter=3",
         "--nbest=2"] + TINY_BASE_ARGS,
        tmp,
    )
    lines = (tmp / "nb2.out").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 6, lines
    for line in lines:
        assert "-1" not in line.split(), line


def test_model_roundtrip_and_unknown_policy(tmp):
    write_text(tmp / "tiny.dic", TINY_DICT)
    write_text(tmp / "unseen.dic", "bota\tb o t a\n")
    run(
        ["--input=tiny.dic", "--ofile=tiny.out", "--iter=3",
         "--write_model=tiny.model.fst"] + TINY_BASE_ARGS,
        tmp,
    )

    proc = run(
        ["--load_model=true", "--model_file=tiny.model.fst",
         "--input=unseen.dic", "--ofile=unseen.out"] + TINY_BASE_ARGS,
        tmp,
        expected=1,
    )
    assert "unseen.dic:1:" in proc.stderr, proc.stderr
    assert "Unknown alignment unit" in proc.stderr, proc.stderr
    assert not (tmp / "unseen.out").exists() or (
        tmp / "unseen.out"
    ).read_text(encoding="utf-8") == ""

    run(
        ["--load_model=true", "--model_file=tiny.model.fst",
         "--input=unseen.dic", "--ofile=unseen.out",
         "--unknown_policy=floor", "--unknown_weight=10"] + TINY_BASE_ARGS,
        tmp,
    )
    lines = (tmp / "unseen.out").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1, lines
    assert "-1" not in lines[0].split(), lines[0]

    proc = run(
        ["--load_model=true", "--model_file=missing.model.fst",
         "--input=unseen.dic", "--ofile=unseen.out"] + TINY_BASE_ARGS,
        tmp,
        expected=1,
    )
    assert "Failed to read alignment model" in proc.stderr, proc.stderr


def test_weights_and_normalization(tmp):
    weighted = (
        "casa\tk a z a\t2.0\n"
        "casa\tk a z a\t1.0\n"
        "caso\tk a z u\t1.0\n"
    )
    write_text(tmp / "weighted.dic", weighted)
    run(
        ["--input=weighted.dic", "--ofile=w.out", "--iter=3",
         "--thresh=0"] + TINY_BASE_ARGS,
        tmp,
    )
    run(
        ["--input=weighted.dic", "--ofile=wn.out", "--iter=3",
         "--thresh=0", "--normalize_pronunciations=true"] + TINY_BASE_ARGS,
        tmp,
    )
    assert len((tmp / "w.out").read_text(encoding="utf-8").splitlines()) == 3
    assert len((tmp / "wn.out").read_text(encoding="utf-8").splitlines()) == 3


def test_smoothing_and_penalties(tmp):
    write_text(tmp / "tiny.dic", TINY_DICT)
    run(
        ["--input=tiny.dic", "--ofile=smooth.out", "--iter=3",
         "--smooth=0.5", "--penalty_delete=1.5", "--penalty_insert=2.0",
         "--penalty_substitute=0.5", "--restrict=false"] + TINY_BASE_ARGS,
        tmp,
    )
    lines = (tmp / "smooth.out").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3, lines

    run(
        ["--input=tiny.dic", "--ofile=empen.out", "--iter=2",
         "--penalize_em=true", "--penalty_substitute=0.25", "--smooth=0.1"]
        + TINY_BASE_ARGS,
        tmp,
    )
    lines = (tmp / "empen.out").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3, lines


def test_grow_independent_and_capped(tmp):
    write_text(tmp / "grow.dic", "x\ta b\n")
    proc = run(
        ["--input=grow.dic", "--ofile=grow.out", "--iter=1",
         "--grow=true", "--grow_max=3", "--seq1_max=1", "--seq2_max=1",
         "--seq1_del=false", "--seq2_del=false"],
        tmp,
    )
    assert "Grew alignment maxima" in proc.stderr, proc.stderr
    out = (tmp / "grow.out").read_text(encoding="utf-8").splitlines()
    assert len(out) == 1 and out[0].strip(), out

    proc = run(
        ["--input=grow.dic", "--ofile=cap.out", "--iter=1",
         "--grow=true", "--grow_max=1", "--seq1_max=1", "--seq2_max=1",
         "--seq1_del=false", "--seq2_del=false"],
        tmp,
    )
    assert "grow_max=1 reached" in proc.stderr, proc.stderr
    assert (tmp / "cap.out").read_text(encoding="utf-8") == ""


def test_threads(tmp):
    write_text(tmp / "tiny.dic", TINY_DICT)
    args = [
        "--input=tiny.dic", "--iter=3", "--thresh=0",
    ] + TINY_BASE_ARGS
    run(args + ["--ofile=t1.out", "--threads=1"], tmp)
    run(args + ["--ofile=t2.out", "--threads=2"], tmp)
    assert (tmp / "t1.out").read_text(encoding="utf-8") == (
        tmp / "t2.out"
    ).read_text(encoding="utf-8")

    run(args + ["--ofile=t2.far", "--threads=2", "--lattice=true"], tmp)
    assert (tmp / "t2.far").stat().st_size > 0

    proc = run(
        ["--input=tiny.dic", "--ofile=bad.out", "--threads=-1"]
        + TINY_BASE_ARGS,
        tmp,
        expected=1,
    )
    assert "--threads" in proc.stderr, proc.stderr


def test_bad_flags(tmp):
    write_text(tmp / "tiny.dic", TINY_DICT)
    for flag in [
        "--unknown_policy=bad",
        "--unknown_weight=-1",
        "--nbest=0",
        "--path_beam=0",
        "--seq1_max=0",
        "--iter=0",
        "--smooth=-1",
        "--penalty_delete=-1",
        "--penalty_insert=-1",
        "--penalty_substitute=-1",
        "--grow_max=-1",
    ]:
        proc = run(
            ["--input=tiny.dic", "--ofile=bad.out", flag] + TINY_BASE_ARGS,
            tmp,
            expected=1,
        )
        assert "Error:" in proc.stderr, proc.stderr


def main():
    if not BIN.exists():
        raise SystemExit("aligner binary not found: %s" % BIN)
    tests = [
        test_basic_training,
        test_bom_crlf_and_blank_lines,
        test_malformed_inputs,
        test_early_stopping,
        test_seq_max_three_and_nbest,
        test_model_roundtrip_and_unknown_policy,
        test_weights_and_normalization,
        test_smoothing_and_penalties,
        test_grow_independent_and_capped,
        test_threads,
        test_bad_flags,
    ]
    for test in tests:
        with tempfile.TemporaryDirectory(prefix="phonetisaurus-align-test-") as td:
            test(Path(td))
        print("PASS", test.__name__)
    print("All %d aligner tests passed." % len(tests))


if __name__ == "__main__":
    main()

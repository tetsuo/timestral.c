"""Compare CLI output to the native library without importing PyTorch.

Some Linux wheels load a private libopenblas.so.0 into the Python process.
Keep it out of this check so both sides use the same BLAS.
"""
import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from binding import Native


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)

    args = parser.parse_args()

    cli = args.library.resolve().with_name("timestral")
    model = str(args.model.resolve())
    base = ["--model", model, "--values", "1,2,nan,4,5"]

    def run(*arguments, stdin=""):
        return subprocess.run([cli, *arguments], input=stdin, capture_output=True, text=True)

    native = Native(args.library, args.model)
    try:
        for horizon, flags in [(5, ["--horizon", "5"]), (24, [])]:
            result = run(*base, *flags)
            result.check_returncode()
            assert not result.stderr

            data = json.loads(result.stdout)
            assert set(data) == {"median", "p10", "p90"}

            expected = native.forecast([1, 2, np.nan, 4, 5], horizon)
            for key, index in [("median", 10), ("p10", 2), ("p90", 18)]:
                np.testing.assert_allclose(data[key], expected[0, 0, :, index], atol=1e-6, rtol=1e-6)
    finally:
        native.close()

    reference = run(*base, "--horizon", "7")
    reference.check_returncode()

    def check_csv(*flags, stdin=""):
        result = run("--model", model, *flags, "--horizon", "7", stdin=stdin)
        result.check_returncode()
        assert not result.stderr and result.stdout == reference.stdout, result

    check_csv(stdin="1\n2\nnan\n4\n5")
    check_csv(stdin="date,sales\nMon,1\nTue,2\nWed,\nThu,4\nFri,5\n")
    check_csv("--csv", "-", stdin="\ufeffsales\r\n\r\n 1 \r\n2e0\r\nNaN\r\n4\r\n5\r\n")

    # Column numbers must not skip the first data row.
    rows = '"a,b",1,9\n"c""d","2",8\ne,"",7\nf,4,6\ng,5,5\n'
    check_csv("--column", "2", stdin=rows)

    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "sales.csv"
        path.write_text('day,"gross, sales",total\n' + rows)
        check_csv("--csv", path, "--column", "gross, sales")
        check_csv("--csv", path, "--column", "2")

        missing = run("--model", model, "--csv", Path(tmp) / "absent.csv")
        assert missing.returncode == 2 and not missing.stdout and "absent.csv" in missing.stderr

    for flags, csv, message in [
        ([], "sales\n", "no CSV observations"),
        ([], "day,sales\nMon,1\nTue,nope\n", "line 3"),
        ([], "1,2\n3\n", "line 2"),
        ([], 'x,"1\n', "line 1"),
        ([], '1\n"2"oops\n', "line 2"),
        ([], "1\x00,2\n", "line 1"),
        ([], "inf\n1\n", "line 1"),
        ([], "1\n1e100\n", "line 2"),
        (["--column", "missing"], "day,sales\nMon,1\n", "missing"),
        (["--column", "sales"], "sales,sales\n1,2\n", "duplicate"),
        (["--column", "0"], "1\n", "column"),
        (["--column", "3"], "1,2\n", "column 3"),
    ]:
        result = run("--model", model, *flags, stdin=csv)
        assert result.returncode == 2 and not result.stdout and message in result.stderr, result

    help_result = run("--help")
    assert help_result.returncode == 0 and not help_result.stderr
    assert help_result.stdout.startswith("Usage: timestral ")
    assert len(help_result.stdout.splitlines()) == 1

    invalid = [[], ["--model", model], ["--values", "1,2"], ["--model"], ["--values"], ["--horizon"]]
    for value in ("0", "-1", "abc", "999999999999999999999"):
        invalid.append(base + ["--horizon", value])
    for value in ("", "1,,2", "1,", "abc", "inf", "1e99"):
        invalid.append(base + ["--values", value])

    invalid.extend([base + ["--csv", "-"], base + ["--column", "1"], ["--csv"], ["--column"]])
    for flag in ("--demo", "--max-context", "--block-patches", "--no-symmetric", "--no-clip"):
        invalid.append(base + [flag])

    for arguments in invalid:
        result = run(*arguments)
        assert result.returncode == 2 and not result.stdout and result.stderr, (arguments, result)

    result = run("--model", "/no/such/timestral-model", "--values", "1,2")
    assert result.returncode == 1 and not result.stdout and result.stderr

    print("ok: inline, stdin and file CSV forecasts, JSON, default horizon, help, and invalid inputs")


if __name__ == "__main__":
    main()

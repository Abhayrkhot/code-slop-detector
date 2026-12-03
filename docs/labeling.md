# Labeling the gold set

The gold set is the project's primary test: people mark slop in held-out files, and every system
is scored against those marks. The rules for it are in `protocol.md` (2026-12-03 amendment); this
page is the annotator's guide.

## Open the tool

On the build box, `scripts/label.sh` starts the tool (it keeps running and restarts on boot).
Open `http://<box-tailnet-ip>:8766` from any machine in the tailnet, enter your name once, and
start. Your labels are saved to `data/gold/labels/<name>.jsonl` the moment you press Enter.

## What you see, and what you do not

You see one file at a time: canonical (ruff-formatted) Python with line numbers. Some files were
written by people before 2021, some by language models; the tool does not say which, and it never
shows the model's or the judge's labels. Do not look them up.

## How to label

1. Read the file. Select the lines a reviewer would point at: click a line, shift-click or drag to
   extend, or move with `j`/`k` (with `shift` to extend).
2. Press the label's key (`1` to `8`). Press it again on the same selection to remove it. A line
   can carry several labels.
3. Press `Enter` to save and move on. A file with no spans is saved as "no slop" after a second
   `Enter`, which is a real answer, not a skip.
4. Press `s` to skip a file you cannot judge (an unfamiliar framework, generated tables). Skipped
   files are left out of the gold set.

| Key | Label | Mark |
|---|---|---|
| `1` | restating-comment | the comment or docstring lines |
| `2` | needless-abstraction | the `def`/`class` header (and decorators) |
| `3` | defensive-redundancy | the condition line |
| `4` | silent-fallback | the `except` line through its body, or the masking default |
| `5` | hollow-test | the `def test_` header, or the hollow assert |
| `6` | reinvented-stdlib | the hand-written lines that a builtin replaces |
| `7` | verbose-logic | the roundabout statement's lines |
| `8` | log-noise | the logging or print statements |

The definitions, with what is *not* slop, are beside the code in the tool and in full in
`taxonomy.md`. Scoring is span-overlap, so boundaries need not be exact: point at the right
construct. Mark clear cases; when you would not leave a review comment, do not mark it.

`b` and `n` move to the previous and next file, the box at the top jumps to any file, and saving
a file you went back to returns you to the first file you have not done. Relabeling a file
replaces your earlier labels for it.

## Order and pace

Label in list order. The target is the first 300 files (100 of each group, about 28,000 lines);
nothing is scored against the gold labels until each of them has an answer, and the tool's header
counts toward it. AI-written files are about 60 lines and human files about 110; expect one to
three minutes a file, roughly 8 to 10 hours in all. A second annotator labels only the first 100
files (about 9,000 lines), without seeing the first annotator's labels, to measure agreement.

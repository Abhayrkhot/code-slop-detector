"""Teacher prompts: one system prompt, and several phrasings ("variants") per label for diversity."""

from __future__ import annotations

import textwrap

SYSTEM = """You rewrite Python code to create training data for a code-review model. The model \
learns to spot low-quality patterns that AI coding assistants often produce.

You get one function from a real project and one pattern to introduce. Rewrite the function so \
it contains that pattern, written naturally, the way an AI assistant plausibly would.

Rules:
- Keep the function's name and signature. Keep its behavior unless the pattern itself changes it.
- Change only what the pattern needs. Leave unrelated lines exactly as they are.
- Never add comments that point out, apologize for, or label the pattern.
- Use names and wording a real developer would use. Never name variables, functions or
  docstrings after the pattern (no `unused_x`, `redundant_check`, `my_max_builtin`,
  "hand-written", "for demonstration").
- Return only code: the complete rewritten function in one ```python block, with no explanation."""

VARIANTS: dict[str, list[tuple[str, str]]] = {
    "restating-comment": [
        (
            "narrate",
            "Add comments above most statements that narrate what each line does, such as "
            "'# Loop through the items' or '# Return the result'.",
        ),
        (
            "docstring",
            "Add a long docstring with Args and Returns sections whose descriptions only repeat "
            "the parameter names and types (for example 'name (str): The name.').",
        ),
        ("trailing", "Add trailing comments on many lines that restate what that line does."),
        (
            "mixed",
            "Add a docstring that restates the function name, plus comments that narrate the "
            "obvious steps.",
        ),
    ],
    "needless-abstraction": [
        (
            "class",
            "Move the logic into a new helper class whose __init__ only stores the inputs and "
            "which has a single method that does the work; the function creates the class and "
            "calls that method.",
        ),
        (
            "wrapper",
            "Add a thin wrapper function that only forwards its arguments to another function, "
            "and route the function's logic through it.",
        ),
        (
            "factory",
            "Introduce a factory or manager class with a single trivial implementation and use "
            "it inside the function.",
        ),
        (
            "config",
            "Introduce a small configuration class or dataclass that wraps one or two values "
            "and pass it around instead of the plain values.",
        ),
    ],
    "defensive-redundancy": [
        (
            "after-assign",
            "Add checks that cannot fail given the surrounding code, such as `if x is not "
            "None:` right after x is assigned a value that is never None.",
        ),
        (
            "types",
            "Add isinstance checks that raise TypeError for parameters whose types are already "
            "guaranteed by the type hints or by how the function is called.",
        ),
        (
            "revalidate",
            "Re-validate values that were already validated or computed safely earlier, and "
            "guard loops with `if len(items) > 0:`.",
        ),
        (
            "hasattr",
            "Add hasattr or `is not None` checks for attributes and values that always exist.",
        ),
    ],
    "silent-fallback": [
        (
            "return-default",
            "Wrap the main logic in `try: ... except Exception:` that returns None or an empty "
            "value instead of letting the error surface.",
        ),
        (
            "log-continue",
            "Catch broad exceptions, print or log a short message, and carry on as if nothing "
            "failed.",
        ),
        ("bare-pass", "Wrap a step that can fail in a bare `except:` followed by `pass`."),
        (
            "get-default",
            "Replace direct access to required dict keys or attributes with `.get(key, "
            "default)` or `getattr(obj, name, None)` so that missing values pass silently.",
        ),
        ("suppress", "Use `contextlib.suppress(Exception)` around a step that can fail."),
    ],
    "hollow-test": [
        (
            "existence",
            "Rewrite the assertions so they only check that results are not None or have the "
            "expected type, instead of checking actual values.",
        ),
        ("no-assert", "Remove the meaningful assertions so the test only calls the code."),
        (
            "mock-self",
            "Mock the function under test itself and assert on the mock's configured return value.",
        ),
        (
            "swallow",
            "Wrap the test body in try/except that swallows failures, or replace the assertions "
            "with `assert True`.",
        ),
    ],
    "reinvented-stdlib": [
        (
            "replace-call",
            "Replace the use of `{call}` with an equivalent hand-written loop or helper.",
        ),
        (
            "helper",
            "Add a hand-written helper that reimplements a builtin or standard-library function "
            "(for example max, sum, any, str.join, collections.Counter, os.path.join, or "
            "itertools.chain) and use it in this function.",
        ),
    ],
    "verbose-logic": [
        (
            "bool-branches",
            "Rewrite boolean results as if/else blocks that return or assign True and False, "
            "and compare values to True or False explicitly.",
        ),
        (
            "index-loops",
            "Iterate with `for i in range(len(xs))` and index into sequences instead of "
            "iterating directly.",
        ),
        (
            "temp-vars",
            "Assign intermediate results to temporary variables that are used once or returned "
            "immediately.",
        ),
        (
            "manual-loops",
            "Replace comprehensions and simple expressions with longer manual loops and nested "
            "ifs.",
        ),
    ],
    "log-noise": [
        (
            "emoji",
            "Add print statements with emoji that narrate each step, such as '🚀 Starting...' "
            "and '✅ Done!'.",
        ),
        (
            "info-steps",
            "Add logger.info calls before and after each step saying what is about to happen "
            "and that it succeeded.",
        ),
        (
            "banners",
            "Add banner lines such as print('=' * 50) and section headers around the logic.",
        ),
        ("dump-vars", "Add print or debug statements that dump intermediate variables."),
    ],
    "dead-code": [
        ("unused-vars", "Add local imports or variables that are never used."),
        (
            "unused-param",
            "Add a parameter with a default value that the function never uses.",
        ),
        (
            "unreachable",
            "Add code after a return or raise that can never run, or leave old code commented out.",
        ),
        ("unused-result", "Add a computation whose result is never used."),
    ],
    "placeholder": [
        (
            "real-impl",
            "Replace part of the logic with a simplified stand-in and a comment like '# In a "
            "real implementation, ...'.",
        ),
        (
            "todo",
            "Add TODO or FIXME comments without issue references for things that should be "
            "handled later.",
        ),
        (
            "stub-branch",
            "Replace one branch or step with `pass` and a comment saying it will be implemented "
            "later.",
        ),
        (
            "dummy-data",
            "Use hardcoded dummy data with a comment saying to replace it with real data.",
        ),
    ],
}

TITLES = {
    "restating-comment": "comments or docstrings that only restate the code",
    "needless-abstraction": "needless abstraction",
    "defensive-redundancy": "redundant defensive checks",
    "silent-fallback": "error handling that silently hides failures",
    "hollow-test": "a hollow test that can no longer catch regressions",
    "reinvented-stdlib": "hand-written code that duplicates the standard library",
    "verbose-logic": "roundabout, verbose logic",
    "log-noise": "noisy logging or printing",
    "dead-code": "dead code",
    "placeholder": "placeholder or unfinished code",
}


def instruction(label: str, variant: str, call: str | None = None) -> str:
    text = dict(VARIANTS[label])[variant]
    return text.format(call=call) if "{call}" in text else text


def build_messages(
    label: str,
    variant: str,
    function_code: str,
    path: str,
    cls: str | None,
    imports: list[str],
    call: str | None = None,
) -> list[dict[str, str]]:
    parts = [f"Pattern to introduce: {TITLES[label]}.", instruction(label, variant, call)]
    if label == "needless-abstraction":
        parts.append(
            "You may add new classes or functions directly above the function; return them in "
            "the same code block, followed by the rewritten function."
        )
    parts.append(f"\nFile: {path}")
    if imports:
        parts.append("Imports already in the file:\n" + "\n".join(imports[:25]))
    if cls:
        parts.append(f"The function is a method of class `{cls}`.")
    parts.append(
        "\nFunction to rewrite:\n```python\n" + textwrap.dedent(function_code).rstrip() + "\n```"
    )
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "\n".join(parts)}]

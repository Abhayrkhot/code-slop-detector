# Slop taxonomy (v1, Python)

"Slop" here means code patterns that make a change worse to read, review or maintain, and that
current coding assistants produce often. The labels describe the code, not its author: a human
can write slop and a model can write clean code. Nothing in this project predicts authorship.

Every label is assigned to **lines**. A sample's annotation is a list of spans
`{start, end, label}` with 1-based inclusive line numbers on the canonical (formatted) source.
One line can carry several labels.

## Span rule

Mark the smallest set of lines a reviewer would point at in a review comment:

| Construct | Lines to mark |
|---|---|
| Comments, docstrings | the comment or docstring lines |
| Checks (`if`, `assert`, `isinstance`) | the condition line(s) |
| Exception handling | the `except` line through the end of its handler body |
| Abstractions (functions, classes) | the decorator and `def`/`class` header lines |
| Whole-test problems | the `def test_...` header line |
| Statements (logging, loops, expressions) | the statement's lines |

Metrics are span-overlap based (see `protocol.md`), so exact boundaries matter less than
pointing at the right construct.

## Judgment labels (model targets, primary metric)

These need context and judgment. Rules catch only the most literal cases.

### `restating-comment`
A comment or docstring that only narrates what the adjacent code already says.

```python
# Increment the counter by one          <- restating-comment
counter += 1

def get_user(user_id: int) -> User:
    """Get the user by user id.          <- restating-comment (all docstring lines)

    Args:
        user_id (int): The user id.
    Returns:
        User: The user.
    """
```
Not slop: comments that explain *why*, units, invariants, edge cases, links, or behavior the
code does not make obvious (`# Retry once: the upstream API drops the first request after idle`).

### `needless-abstraction`
A function, class or layer that adds indirection without adding behavior: pass-through wrappers,
classes that hold no state beyond what one method needs, managers/factories/base classes with a
single trivial implementation, config objects that wrap one value.

```python
class DataProcessor:                     <- needless-abstraction
    def __init__(self, data):
        self.data = data
    def process(self):
        return [x * 2 for x in self.data]

def load_config(path):                   <- needless-abstraction
    return read_json(path)
```
Not slop: wrappers that adapt an interface, add validation, caching, or are an intended public
extension point.

### `defensive-redundancy`
Checks that cannot fail given the surrounding code, or repeat validation already done.

```python
client = HttpClient(base_url)
if client is not None:                   <- defensive-redundancy
    client.get("/health")

if len(items) > 0:                       <- defensive-redundancy (loop already handles empty)
    for item in items:
        handle(item)
```
Not slop: validating external input at a public boundary, or checks that guard a real `None`.

### `silent-fallback`
Code that hides failure: broad `except` that passes, returns a default, or logs and carries on;
defaults that mask a missing required value.

```python
try:
    cfg = json.loads(raw)
except Exception:                        <- silent-fallback (except line + body)
    cfg = {}

api_key = settings.get("api_key", "")    <- silent-fallback (a required key should fail loudly)
```
Not slop: narrow exceptions handled on purpose (`except FileNotFoundError: return DEFAULTS`).

### `hollow-test`
A test that cannot catch a regression: no assertion, `assert True`, asserting only that a
result exists or has a type, asserting that a mock returned what it was configured to return,
mocking the unit under test, or swallowing the failure.

```python
def test_parse():                        <- hollow-test (header: no assertion at all)
    parse("a,b")

def test_fetch(mocker):
    mocker.patch("app.fetch", return_value=1)
    assert app.fetch() == 1              <- hollow-test (tests the mock)
```

### `reinvented-stdlib`
Hand-written code that duplicates a builtin or standard-library function.

```python
largest = items[0]                       <- reinvented-stdlib (these four lines: max(items))
for x in items:
    if x > largest:
        largest = x
```
Not slop: a custom version with different semantics that the code relies on.

### `verbose-logic`
A roundabout way to write something simple. Only clear cases, not style preferences.

```python
if is_valid:                             <- verbose-logic (4 lines: return is_valid)
    return True
else:
    return False

for i in range(len(names)):              <- verbose-logic (index only used as names[i])
    print(names[i])

result = compute(x)                      <- verbose-logic (assign then return)
return result
```

### `log-noise`
Logging or printing that narrates routine steps or decorates output: emoji, banners,
"Starting X" / "Successfully did X" around trivial work, dumping every variable, leftover debug
prints.

```python
print("🚀 Starting data processing...")  <- log-noise
logger.info("=" * 50)                    <- log-noise
logger.info(f"Successfully loaded {len(rows)} rows!")  <- log-noise (when nothing can fail)
```
Not slop: logs that record decisions, failures, or state an operator needs.

## Mechanical labels (rule-detected, reported separately)

Static rules find these reliably. The model is trained on them as auxiliary targets, but the
project's claims are about the judgment labels.

### `dead-code`
Unused imports, variables and parameters, unreachable statements, commented-out code, and
functions the file defines but never references (file-local evidence only).

### `placeholder`
Stub or deferred code left in: `pass` / `...` / `raise NotImplementedError` bodies outside
abstract methods, `TODO`/`FIXME` without an issue reference, and phrases such as "in a real
implementation", "for now", "simplified version", "replace with actual", dummy data.

### `hallucinated-import`
Imports of modules or names that do not exist (in the standard library, the project, or the
known package set). Rule-only: a 150M model cannot know every API, so this label is not a model
target.

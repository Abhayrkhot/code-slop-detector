"""M3: inject one slop pattern into one function of a human file with a teacher model.

The teacher rewrites a single function; the rewrite is spliced back, the whole file is
re-canonicalized, and the changed lines are filtered per label (docs/taxonomy.md span rule) to
give exact spans. Rewrites whose changes do not match the requested pattern are rejected.
"""

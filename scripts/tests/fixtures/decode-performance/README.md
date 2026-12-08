# Historical budget arithmetic fixture

`budget2-python315-boundary.json` is synthetic evidence of the pre-change Python 3.12+
arithmetic incompatibility, not an experiment ledger or a replacement allowance.

It was generated using Python 3.15.2 and the unchanged `journal.py` extracted from commit
`49f3a64609d42ea49908f67aa33743ac8adfc73d` (PR 134's merge). The producer module's SHA-256 is
`498b6b732d5f00e285a47e2762557f2556d0df5853d008f22399dfc0630e42d8`.
The producer's own replay accepted the completed fixture before it was saved.

Construction uses the protocol's experiment identity and limits, an empty v2 document, and
five reserve/finish pairs in `shared_other`. Each reserves 5000 seconds, then finishes with
charges `[1729.156373, 1094.6864, 4761.3, 2081.48351, 4611.0]` in that order. A sixth unresolved
reservation takes `57600 - sum(charges)`, or `43322.373717` seconds on that interpreter.
Reservation IDs are `python315-0` through `python315-5`, output labels are
`synthetic-output-0` through `synthetic-output-5`, reserve timestamps are `100 + 2 * index`,
and finish timestamps are `101 + 2 * index`. All events were built by the historical
`journal.append`, with its ordinary hash links and materialized snapshots. The file is
`json.dumps(document, indent=2)` followed by one newline, encoded as UTF-8.

Fixture SHA-256: `4c0b84bd051139dc75c82bfe660f158c85c7d8064d7ada643b4c15de3c852a0b`.
The regression pins these bytes and verifies that strict left-to-right replay, budget open
and CLI inspection refuse the boundary reservation while preserving the original ledger.
The committed bytes exercise this refusal on Python 3.9+ without depending on the test
interpreter's own `sum()` behavior or regenerating the fixture.

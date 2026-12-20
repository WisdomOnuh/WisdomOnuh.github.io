# Hospital lab records

**Question:** Which results belong to one lab test, and which were entered more than once?

**Tools:** MySQL

**Data:** Hospital lab order tables. The data is private, so only the queries are included.

## What I did
- Filtered orders by test name to isolate B-HCG results.
- Counted the records in the full orders table.
- Grouped on 13 fields, so only exact repeats count as duplicates.

See [lab_records.sql](lab_records.sql).

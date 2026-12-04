# Engineering Handbook

*Document owner: CTO office · Last reviewed: 2026-09-01 · Status: CURRENT · Classification: Internal*

## Teams and ownership

Each product has one owning engineering team. The owning team writes the code, runs it in production
and answers the tickets about it.

| Team | Owns | Engineering manager | Manager joined Zefira | Main office |
| --- | --- | --- | --- | --- |
| Platform | CloudManager Pro | Tamar Levi | March 2019 | Tel Aviv |
| Data | DataSync | Omer Katz | August 2022 | Haifa |
| Security | SecureVault | Yael Mizrahi | November 2017 | Haifa |
| Billing | Invoicing, plans and payments | Ron Shapira | January 2024 | Tel Aviv |

All four engineering managers report to the CTO, Daniel Ohana.

## Release train

Zefira ships on a **two-week release train**. A release leaves every second Tuesday at 11:00 Israel
time. Code freeze is the Thursday before the release. A change that misses the freeze waits for the
next train; it is not squeezed in.

Hotfixes for P1 incidents may ship at any time, with the approval of the on-call engineer and one
other engineer from the owning team.

## Code review

Every pull request needs **two approvals**, at least one of them from a code owner of the files that
changed. Authors may not approve their own pull request. Pull requests should stay under 400 changed
lines; larger changes are split.

Generated code is reviewed like any other code. The author is responsible for every line they
submit, whoever or whatever wrote it.

## On-call

Each team runs a weekly on-call rotation. The handover is on **Sunday at 10:00** Israel time. The
on-call engineer carries the pager for P1 tickets at any hour and for P2 tickets during support
hours. On-call engineers receive NIS 600 per week of on-call, plus time off in lieu for any night
they were paged.

An engineer is not on call more than one week in four.

## Incidents and postmortems

Every P1 and P2 incident gets a written **postmortem within 5 business days**. Postmortems are
blameless: they describe what happened and what will change, not who made a mistake. Action items
from a postmortem get an owner and a date, and are tracked until closed.

## Error budgets

Each product has an availability target (see the product guides). When a product has used up its
monthly error budget, its team stops shipping features and works only on reliability until the
budget recovers.

## Technology

Back-end services are written in Go and Python. Front ends are written in TypeScript. Infrastructure
is described in Terraform. New services must emit structured logs, expose a health endpoint and have
a runbook before they receive production traffic.

## Using AI coding assistants

AI coding assistants are allowed on managed laptops for code classified Internal or Confidential.
They must not be given Restricted data such as customer secrets or production credentials (see the
Security and Data Policy). Every AI-assisted change goes through normal code review.

# Release Notes — 2026

*Document owner: Product management · Updated after every release · Classification: Public*

## CloudManager Pro

### Version 5.2 — released 2026-09-15

- **FinOps export.** Cost data can be exported in the FOCUS format for finance teams.
- **Anomaly explanations.** Each cost anomaly now comes with a short written explanation of the
  resources that caused it.
- The weekly email report moved from Monday to Sunday morning.

### Version 5.1 — released 2026-06-09

- Support for Azure reservations and savings plans in the cost view.
- Budget alerts can be sent to Microsoft Teams as well as to Slack and email.

### Version 5.0 — released 2026-02-17

- New inventory search with filters for tag, region and resource type.
- Rightsizing suggestions for virtual machines.
- **Deprecation:** version 1 of the REST API is deprecated and will be removed on 2027-03-31.
  Use version 2.

## DataSync

### Version 3.4 — released 2026-10-06

- **Auto-evolve is on by default** for new pipelines. Existing pipelines keep their setting.
- New destinations for vector databases.
- The Business plan's shortest sync interval dropped from 5 minutes to 1 minute.

### Version 3.3 — released 2026-05-12

- Column masking for personal data on the Business and Enterprise plans.
- Quarantine table for rows that fail validation (error DS-4120).

## SecureVault

### Version 2.8 — released 2026-11-03

- **Hybrid post-quantum key exchange (ML-KEM)** can be enabled per cluster.
- Audit log search by secret path.
- The default rotation interval stays at 90 days.

### Version 2.7 — released 2026-04-21

- Dynamic database credentials for PostgreSQL and MySQL on the Advanced plan.
- The rotation grace period was extended from 12 hours to 24 hours.

## Upcoming

- CloudManager Pro 5.3 is planned for the first quarter of 2027 with Kubernetes cost allocation.
- DataSync 3.5 is planned for the first quarter of 2027 with a connector SDK.

Planned dates are targets, not commitments.

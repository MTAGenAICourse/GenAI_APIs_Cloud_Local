# Security and Data Policy

*Document owner: Security team · Effective: 2026-02-01 · Status: CURRENT · Classification: Internal*

## Data classification

Every document, dataset and message at Zefira belongs to one of four classes.

| Class | Examples | Who may see it |
| --- | --- | --- |
| Public | Product guides, pricing, blog posts | Anyone |
| Internal | Policies, handbooks, roadmaps | All employees |
| Confidential | Source code, customer lists, contracts, financial results before publication | Employees who need it for their work |
| Restricted | Customer secrets, production credentials, encryption keys, personal data of customers' users | Named individuals only, logged access |

When a document mixes classes, the highest class applies to the whole document.

## Rules for AI tools

- **Restricted** data must never be entered into any external AI tool, chatbot or coding assistant.
- **Confidential** data may be used with the approved internal assistant, *Zefi*, which runs inside
  the company's own cloud tenant, and with local models that run entirely on a managed laptop.
- **Internal** and **Public** data may be used with any AI tool on the approved-tools list.
- Output from an AI tool is a draft. The employee who uses it is responsible for checking it.

Answers given to customers that were drafted by AI must be based on the knowledge base and must be
reviewed by a person before they are sent.

## Data residency

Customer data is stored in the region the customer chooses when the account is created, and does
not leave that region.

| Customer region | Data centre location |
| --- | --- |
| European Union | Frankfurt |
| Israel | Tel Aviv |
| United States | Virginia |

Backups are stored in the same region as the data and are kept for 35 days.

## Access and devices

- Multi-factor authentication is mandatory for every company system.
- Passwords must be at least 14 characters long. Password managers are provided.
- Laptops are encrypted and managed by IT. A lost or stolen laptop must be reported within 1 hour.
- Production access is granted per incident and expires automatically after 8 hours.

## Reporting a security incident

Anyone who suspects a security incident must report it **within 1 hour** to security@zefira.example
or to the Security on-call. Report first and investigate second: an early false alarm is welcome.
A suspected breach involving customer data is a P1 incident under the Support Runbook.

## Customer notification

If an incident affected customer data, the affected customers are notified without undue delay and
no later than 72 hours after the incident is confirmed.

## Retention

- Support tickets: 3 years.
- Audit logs: 1 year by default, longer where the customer's plan says so.
- Recruitment records of candidates who were not hired: 12 months.

## Training

Every employee completes security awareness training within 30 days of joining and once a year
after that.

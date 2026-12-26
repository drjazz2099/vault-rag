---
title: Incident Postmortem INC-412
classification: confidential
tags: [incident, postmortem, billing]
---

# Incident Postmortem INC-412 (Project Helvetia)

During Tuesday's dry-run for Project Helvetia, anna.meier@helvetia-example.ch observed duplicate settlement retries targeting account CH93 0076 2011 6238 5295 7.

Key takeaway: adding an idempotency key per batch and verifying checksums locally prevented duplicate postings. Follow-up verification is assigned to anna.meier@helvetia-example.ch.

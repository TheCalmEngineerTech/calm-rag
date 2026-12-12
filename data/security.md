# Cloud security

IAM (Identity and Access Management) decides who can do what on which resource. The golden rule is least privilege: give each person or service only the permissions it needs.

Most real cloud breaches are not dramatic hacks. They usually come from misconfiguration: a storage bucket left public, an access key pasted into code and pushed to GitHub, or accounts with far more permissions than needed.

Secrets such as passwords and API keys belong in a secret manager (AWS Secrets Manager or Google Secret Manager), never in source code.

Encryption at rest protects stored data; encryption in transit (TLS) protects data moving over the network. A key management service (KMS) stores the master keys.

If an access key leaks: disable it immediately, check the audit logs (CloudTrail or Cloud Audit Logs) for what it was used for, remove anything an attacker created, rotate related secrets and move to keyless authentication.

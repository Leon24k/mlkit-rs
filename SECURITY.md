# Security Policy

## Supported versions

Security fixes are released for the latest `1.x` version.

## Reporting a vulnerability

Please do not open a public issue. Report it privately through GitHub:
**[Report a vulnerability](https://github.com/Leon24k/mlkit-rs/security/advisories/new)**
(the *Security* tab of the repository).

Include the affected version, what an attacker can do, and a minimal way to
reproduce it. You should get a reply within a week. Once a fix is released the
advisory is published and you are credited unless you ask otherwise.

## Scope

mlkit-rs forbids `unsafe` code, so memory-safety bugs would come from a
dependency. Things worth reporting include:

- A crafted artifact file (`Artifact::from_json_*` / `from_msgpack_*`) or CSV
  input that causes a panic, unbounded memory use, or a hang when loaded.
- A dependency with a known advisory that affects this crate.

Loading an artifact never executes code from the file, unlike Python pickles,
but you should still only load artifacts from sources you trust.

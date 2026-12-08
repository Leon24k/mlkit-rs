# Stability & Versioning

- `mlkit-rs` follows [Semantic Versioning](https://semver.org). From 1.0, breaking
  changes to public APIs only happen in a new major version.
- **MSRV**: Rust 1.88. Raising it is a minor-version change and is called out in
  the changelog.
- **Experimental features** are outside the semver guarantee: currently only the
  `perpetual` adapter (it depends on a pre-release crate).
- **Artifacts**: the serialized format carries `ARTIFACT_FORMAT_VERSION`; a format
  change bumps it, and loading an unsupported version returns an error.
- Every release is listed in `CHANGELOG.md`.

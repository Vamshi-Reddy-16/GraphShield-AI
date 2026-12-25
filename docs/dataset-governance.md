# Dataset governance

| Dataset | Classification | Repository policy |
|---|---|---|
| `synthetic_ci_fixture` | Internal synthetic fixture | Safe for tests and public demonstrations; labels include unknown `-1`. |
| IBM AMLSim sample | Independently published simulation | Raw files remain ignored; verify downstream sample terms before redistribution. |
| Elliptic mirror | Research-restricted/local-only | Raw, prediction, checkpoint, and derived experiment artifacts remain local. |

Unknown labels are never relabelled as legitimate. Public screenshots and
examples use the synthetic fixture only. Exports must not include restricted
dataset content unless reuse permission is independently established.

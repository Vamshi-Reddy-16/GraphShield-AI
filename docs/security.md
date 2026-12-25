# Security policy

Please report vulnerabilities privately to the repository owner rather than
opening an issue with exploit details. Never submit credentials, personal
financial records, or raw private data. This software is not a banking system;
local demo endpoints are intended for loopback use only.

Set `GRAPHSHIELD_API_TOKEN` to require an `X-API-Key` on review creation and
review updates. The default local mode leaves this unset for the offline demo;
production deployments must use a secret manager and an authenticated proxy.


# Optional infrastructure architecture

The Kubernetes manifests and Terraform files are deployment architecture,
not a deployed environment. No `terraform apply` has been run and no paid
cloud resource is provisioned by this project. Validate with `terraform fmt`
and `terraform validate` in an authorized environment, then review IAM,
private networking, HTTPS, backups and teardown before any deployment.

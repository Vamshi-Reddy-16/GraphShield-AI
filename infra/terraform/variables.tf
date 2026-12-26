variable "aws_region" {
  type    = string
  default = "us-east-1"
}

variable "artifact_bucket_name" {
  type        = string
  description = "Globally unique bucket name supplied at deployment time"
}

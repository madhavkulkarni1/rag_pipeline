# AWS deployment

Deployment resources are intentionally not provisioned in the foundation phase. The planned target is an API service and separate ingestion worker on ECS Fargate, with S3, SQS, PostgreSQL, ECR, and CloudWatch. Validate region, network egress, and cost assumptions before provisioning.

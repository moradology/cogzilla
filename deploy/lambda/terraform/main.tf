terraform {
  required_version = ">= 1.5"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = ">= 6.28.0"
    }
    null = {
      source  = "hashicorp/null"
      version = ">= 3.2"
    }
  }
}

locals {
  arch_triple = var.architecture == "arm64" ? "aarch64-unknown-linux-gnu" : "x86_64-unknown-linux-gnu"
  release_url = "https://github.com/moradology/cogzilla/releases/download/${var.cogzilla_version}/cogzilla-lambda-${var.cogzilla_version}-${local.arch_triple}.zip"
  zip_file    = var.zip_path != "" ? var.zip_path : "${path.module}/.cogzilla-lambda-${var.cogzilla_version}-${var.architecture}.zip"

  base_env = {
    COGZILLA_CACHE_MB              = tostring(var.cache_mb)
    COGZILLA_DISK_CACHE_MB         = tostring(var.disk_cache_mb)
    COGZILLA_DISK_CACHE_DIR        = "/tmp/cogzilla-cache"
    COGZILLA_TILE_CACHE_MB         = tostring(var.tile_cache_mb)
    COGZILLA_CACHE_CONTROL_MAX_AGE = tostring(var.cache_control_max_age)
    RUST_LOG                       = var.log_level
  }
  allowlist_env = length(var.allowed_url_prefixes) > 0 ? {
    COGZILLA_ALLOWED_URL_PREFIXES = join(",", var.allowed_url_prefixes)
  } : {}
  env_vars = merge(local.base_env, local.allowlist_env, var.extra_env)
}

# Automatically fetch the prebuilt release zip when zip_path is not provided.
resource "null_resource" "download_release" {
  count = var.zip_path == "" ? 1 : 0

  triggers = {
    version      = var.cogzilla_version
    architecture = var.architecture
  }

  provisioner "local-exec" {
    command = "curl -fsSL '${local.release_url}' -o '${local.zip_file}'"
  }
}

data "aws_iam_policy_document" "lambda_assume" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["lambda.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "cogzilla" {
  name               = "${var.function_name}-lambda-role"
  assume_role_policy = data.aws_iam_policy_document.lambda_assume.json
  tags               = var.tags
}

resource "aws_iam_role_policy_attachment" "basic_logs" {
  role       = aws_iam_role.cogzilla.name
  policy_arn = "arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole"
}

data "aws_iam_policy_document" "s3_read" {
  count = length(var.s3_bucket_arns) > 0 ? 1 : 0
  statement {
    actions   = ["s3:GetObject"]
    resources = [for arn in var.s3_bucket_arns : "${trimsuffix(arn, "/")}/*"]
  }
}

resource "aws_iam_role_policy" "s3_read" {
  count  = length(var.s3_bucket_arns) > 0 ? 1 : 0
  name   = "${var.function_name}-s3-read"
  role   = aws_iam_role.cogzilla.id
  policy = data.aws_iam_policy_document.s3_read[0].json
}

resource "aws_lambda_function" "cogzilla" {
  # Release changes already update the filename and trigger a new download at apply.
  function_name    = var.function_name
  role             = aws_iam_role.cogzilla.arn
  runtime          = "provided.al2023"
  architectures    = [var.architecture]
  handler          = "bootstrap"
  filename         = local.zip_file
  source_code_hash = var.zip_path != "" ? filebase64sha256(var.zip_path) : null
  memory_size      = var.memory_size
  timeout          = var.timeout

  ephemeral_storage {
    size = var.ephemeral_storage_mb
  }

  environment {
    variables = local.env_vars
  }

  tags       = var.tags
  depends_on = [null_resource.download_release, aws_iam_role_policy_attachment.basic_logs]
}

resource "aws_lambda_function_url" "cogzilla" {
  function_name      = aws_lambda_function.cogzilla.function_name
  authorization_type = var.function_url_auth_type

  cors {
    allow_origins = var.cors_allow_origins
    allow_methods = ["GET", "POST"]
    allow_headers = ["*"]
  }
}

# Explicit grants also cover existing URLs and changes from AWS_IAM to NONE.
# Use distinct IDs from the provider's automatic grants on URL creation.
resource "aws_lambda_permission" "public_url" {
  count                  = var.function_url_auth_type == "NONE" ? 1 : 0
  statement_id           = "CogzillaPublicFunctionUrl"
  function_name          = aws_lambda_function_url.cogzilla.function_name
  action                 = "lambda:InvokeFunctionUrl"
  principal              = "*"
  function_url_auth_type = "NONE"
}

resource "aws_lambda_permission" "invoke_via_url" {
  count                    = var.function_url_auth_type == "NONE" ? 1 : 0
  statement_id             = "CogzillaInvokeViaFunctionUrl"
  function_name            = aws_lambda_function_url.cogzilla.function_name
  action                   = "lambda:InvokeFunction"
  principal                = "*"
  invoked_via_function_url = true
}

# Optional CloudFront CDN in front of the Function URL (honors cogzilla ETag + Cache-Control).
# Whitelists Accept in the cache key (and forwards it to Lambda) so content-negotiated
# routes like GET /colorMaps/viridis cache PNG, JSON, and HTML variants separately.
resource "aws_cloudfront_cache_policy" "cogzilla" {
  count       = var.enable_cloudfront ? 1 : 0
  name        = "${var.function_name}-tiles-cache-policy"
  default_ttl = var.cache_control_max_age
  max_ttl     = 86400
  min_ttl     = 0

  parameters_in_cache_key_and_forwarded_to_origin {
    cookies_config {
      cookie_behavior = "none"
    }
    headers_config {
      header_behavior = "whitelist"
      headers {
        items = ["Accept"]
      }
    }
    query_strings_config {
      query_string_behavior = "all"
    }
    enable_accept_encoding_brotli = false
    enable_accept_encoding_gzip   = false
  }
}

# Copies the viewer's Host header into X-Forwarded-Host (and defaults X-Forwarded-Proto to https)
# before CloudFront rewrites Host to the Lambda Function URL origin hostname.
resource "aws_cloudfront_function" "forwarded_headers" {
  count   = var.enable_cloudfront ? 1 : 0
  name    = "${var.function_name}-forwarded-headers"
  runtime = "cloudfront-js-2.0"
  comment = "Copy viewer Host to X-Forwarded-Host and default X-Forwarded-Proto to https"
  publish = true
  code    = file("${path.module}/cloudfront_forwarded_headers.js")
}

# Forwards X-Forwarded-Host and X-Forwarded-Proto (plus all query strings) to Lambda while
# leaving Host untouched so Lambda Function URL TLS/routing works.
resource "aws_cloudfront_origin_request_policy" "cogzilla" {
  count   = var.enable_cloudfront ? 1 : 0
  name    = "${var.function_name}-origin-request-policy"
  comment = "Forward viewer host/proto headers and query strings to Lambda Function URL"

  cookies_config {
    cookie_behavior = "none"
  }
  headers_config {
    header_behavior = "whitelist"
    headers {
      items = ["X-Forwarded-Host", "X-Forwarded-Proto"]
    }
  }
  query_strings_config {
    query_string_behavior = "all"
  }
}

resource "aws_cloudfront_distribution" "cogzilla" {
  count           = var.enable_cloudfront ? 1 : 0
  enabled         = true
  is_ipv6_enabled = true
  comment         = "${var.function_name} COG tile CDN"
  price_class     = var.cloudfront_price_class

  origin {
    origin_id   = "cogzilla-lambda"
    domain_name = trimsuffix(replace(aws_lambda_function_url.cogzilla.function_url, "https://", ""), "/")

    custom_origin_config {
      http_port              = 80
      https_port             = 443
      origin_protocol_policy = "https-only"
      origin_ssl_protocols   = ["TLSv1.2"]
    }
  }

  default_cache_behavior {
    target_origin_id         = "cogzilla-lambda"
    viewer_protocol_policy   = "redirect-to-https"
    # CloudFront requires the full 7-method preset to allow POST (used by /points and /statistics).
    allowed_methods          = ["DELETE", "GET", "HEAD", "OPTIONS", "PATCH", "POST", "PUT"]
    cached_methods           = ["GET", "HEAD", "OPTIONS"]
    cache_policy_id          = aws_cloudfront_cache_policy.cogzilla[0].id
    origin_request_policy_id = aws_cloudfront_origin_request_policy.cogzilla[0].id
    compress                 = false

    function_association {
      event_type   = "viewer-request"
      function_arn = aws_cloudfront_function.forwarded_headers[0].arn
    }
  }

  restrictions {
    geo_restriction {
      restriction_type = "none"
    }
  }

  viewer_certificate {
    cloudfront_default_certificate = true
  }

  tags = var.tags
}

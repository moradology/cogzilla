#!/usr/bin/env bash
set -euo pipefail

# One-command AWS Lambda deployer for cogzilla (provided.al2023, arm64 Graviton2).
# Requires configured aws CLI, jq and curl. No Docker, SAM, or Rust required.
#
# Usage:
#   ./deploy.sh                                    # deploy public demo (latest release)
#   ./deploy.sh --bucket my-cogs                   # grant s3:GetObject on s3://my-cogs/*
#   ./deploy.sh --allow-prefixes s3://my-cogs/     # lock down allowed URL prefixes (pass "" to clear)
#   ./deploy.sh --version v0.16.1 --name my-tiler  # custom version / function name
#   ./deploy.sh --zip /path/to/bootstrap.zip       # deploy a locally built zip
#   ./deploy.sh --destroy                          # delete Lambda function and IAM role

NAME="cogzilla"
REGION="${AWS_REGION:-${AWS_DEFAULT_REGION:-us-east-1}}"
VERSION="latest"
MEMORY=1769
CACHE_MB=256
DISK_CACHE_MB=256
BUCKET=""
ALLOW_PREFIXES=""
ALLOW_PREFIXES_SET=false
ZIP_PATH=""
DESTROY=false
REPO="moradology/cogzilla"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --name)           NAME="$2"; shift 2 ;;
    --region)         REGION="$2"; shift 2 ;;
    --version)        VERSION="$2"; shift 2 ;;
    --memory)         MEMORY="$2"; shift 2 ;;
    --cache-mb)       CACHE_MB="$2"; shift 2 ;;
    --disk-cache-mb)  DISK_CACHE_MB="$2"; shift 2 ;;
    --bucket)         BUCKET="$2"; shift 2 ;;
    --allow-prefixes) ALLOW_PREFIXES="$2"; ALLOW_PREFIXES_SET=true; shift 2 ;;
    --zip)            ZIP_PATH="$2"; shift 2 ;;
    --destroy)        DESTROY=true; shift ;;
    -h|--help)
      sed -n '3,14p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *) echo "Unknown flag: $1" >&2; exit 1 ;;
  esac
done

command -v aws >/dev/null || { echo "Error: aws CLI is required (https://aws.amazon.com/cli/)" >&2; exit 1; }

if [[ "$DESTROY" == true ]]; then
  ROLE_NAME="${NAME}-lambda-role"
  echo "Deleting Lambda function '$NAME' in $REGION..."
  aws lambda delete-function-url-config --region "$REGION" --function-name "$NAME" 2>/dev/null || true
  aws lambda delete-function --region "$REGION" --function-name "$NAME" 2>/dev/null || true
  echo "Cleaning up IAM role '$ROLE_NAME' and attached policies..."
  aws iam delete-role-policy \
    --role-name "$ROLE_NAME" \
    --policy-name "${NAME}-s3-read" 2>/dev/null || true
  aws iam detach-role-policy \
    --role-name "$ROLE_NAME" \
    --policy-arn arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole 2>/dev/null || true
  aws iam delete-role \
    --role-name "$ROLE_NAME" 2>/dev/null || true
  echo "Deleted."
  exit 0
fi

command -v jq >/dev/null || { echo "Error: jq is required" >&2; exit 1; }
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

# 1. Obtain bootstrap zip
if [[ -z "$ZIP_PATH" ]]; then
  if [[ "$VERSION" == "latest" ]]; then
    VERSION="$(curl -fsSL "https://api.github.com/repos/$REPO/releases/latest" \
      | sed -n 's/.*"tag_name":[[:space:]]*"\([^"]*\)".*/\1/p' | head -n1)"
    [[ -n "$VERSION" ]] || { echo "Error: could not resolve latest release tag" >&2; exit 1; }
  else
    VERSION="v${VERSION#v}"
  fi
  URL="https://github.com/$REPO/releases/download/$VERSION/cogzilla-lambda-$VERSION-aarch64-unknown-linux-gnu.zip"
  ZIP_PATH="$TMP_DIR/cogzilla-lambda.zip"
  echo "Downloading $URL..."
  curl -fL --progress-bar "$URL" -o "$ZIP_PATH"
fi

# 2. Ensure minimal IAM execution role exists
ROLE_NAME="${NAME}-lambda-role"
if ! ROLE_ARN="$(aws iam get-role --role-name "$ROLE_NAME" --query 'Role.Arn' --output text 2>/dev/null)"; then
  echo "Creating IAM role '$ROLE_NAME'..."
  TRUST='{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"lambda.amazonaws.com"},"Action":"sts:AssumeRole"}]}'
  ROLE_ARN="$(aws iam create-role \
    --role-name "$ROLE_NAME" \
    --assume-role-policy-document "$TRUST" \
    --query 'Role.Arn' --output text)"
  aws iam attach-role-policy \
    --role-name "$ROLE_NAME" \
    --policy-arn arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole
  echo "Waiting 8s for IAM role propagation..."
  sleep 8
fi

if [[ -n "$BUCKET" ]]; then
  echo "Granting s3:GetObject on s3://$BUCKET/*..."
  POLICY="{\"Version\":\"2012-10-17\",\"Statement\":[{\"Effect\":\"Allow\",\"Action\":[\"s3:GetObject\"],\"Resource\":\"arn:aws:s3:::${BUCKET}/*\"}]}"
  aws iam put-role-policy \
    --role-name "$ROLE_NAME" \
    --policy-name "${NAME}-s3-read" \
    --policy-document "$POLICY"
fi

# 3. Update code before reading the environment and its matching revision.
FUNC_EXISTS=false
if aws lambda get-function-configuration \
    --region "$REGION" --function-name "$NAME" --query FunctionName \
    >/dev/null 2>"$TMP_DIR/aws.err"; then
  FUNC_EXISTS=true
  echo "Updating existing Lambda function '$NAME' in $REGION..."
  aws lambda update-function-code \
    --region "$REGION" \
    --function-name "$NAME" \
    --zip-file "fileb://$ZIP_PATH" \
    --architectures arm64 >/dev/null
  aws lambda wait function-updated --region "$REGION" --function-name "$NAME"
  aws lambda get-function-configuration \
    --region "$REGION" --function-name "$NAME" --output json \
    >"$TMP_DIR/current.json"
  REVISION_ID="$(jq -er '.RevisionId // error("Missing Lambda revision ID")' "$TMP_DIR/current.json")"
elif grep -q '(ResourceNotFoundException)' "$TMP_DIR/aws.err"; then
  echo '{}' >"$TMP_DIR/current.json"
else
  cat "$TMP_DIR/aws.err" >&2
  exit 1
fi

# Lambda replaces the entire Variables map. Keep existing values out of logs and arguments.
jq -e --arg cache "$CACHE_MB" --arg disk "$DISK_CACHE_MB" \
  --arg prefixes "$ALLOW_PREFIXES" --argjson set_prefixes "$ALLOW_PREFIXES_SET" '
  .Environment
  | if .Error then error("Cannot read existing Lambda environment") else . end
  | (.Variables // {}) + {
      COGZILLA_CACHE_MB: $cache,
      COGZILLA_DISK_CACHE_MB: $disk,
      COGZILLA_DISK_CACHE_DIR: "/tmp/cogzilla-cache",
      COGZILLA_CACHE_CONTROL_MAX_AGE: "3600",
      RUST_LOG: "info"
    }
  | if $set_prefixes then
      if $prefixes == "" then del(.COGZILLA_ALLOWED_URL_PREFIXES)
      else .COGZILLA_ALLOWED_URL_PREFIXES = $prefixes end
    else . end
  | {Variables: .}
' "$TMP_DIR/current.json" >"$TMP_DIR/environment.json"

# 4. Create the function or update the configuration we just read.
if [[ "$FUNC_EXISTS" == true ]]; then
  aws lambda update-function-configuration \
    --region "$REGION" \
    --function-name "$NAME" \
    --revision-id "$REVISION_ID" \
    --memory-size "$MEMORY" \
    --timeout 30 \
    --environment "file://$TMP_DIR/environment.json" >/dev/null
  aws lambda wait function-updated --region "$REGION" --function-name "$NAME"
else
  echo "Creating Lambda function '$NAME' (provided.al2023, arm64, ${MEMORY} MiB) in $REGION..."
  aws lambda create-function \
    --region "$REGION" \
    --function-name "$NAME" \
    --runtime provided.al2023 \
    --architectures arm64 \
    --handler bootstrap \
    --role "$ROLE_ARN" \
    --zip-file "fileb://$ZIP_PATH" \
    --memory-size "$MEMORY" \
    --timeout 30 \
    --environment "file://$TMP_DIR/environment.json" >/dev/null
fi
aws lambda wait function-active-v2 --region "$REGION" --function-name "$NAME"

# 5. Create a public URL if missing. Preserve existing IAM-protected URLs.
if ! URL_CONFIG="$(aws lambda get-function-url-config \
    --region "$REGION" --function-name "$NAME" --output json 2>"$TMP_DIR/aws.err")"; then
  if ! grep -q '(ResourceNotFoundException)' "$TMP_DIR/aws.err"; then
    cat "$TMP_DIR/aws.err" >&2
    exit 1
  fi
  echo "Creating public HTTPS Function URL..."
  URL_CONFIG="$(aws lambda create-function-url-config \
    --region "$REGION" \
    --function-name "$NAME" \
    --auth-type NONE \
    --cors 'AllowOrigins=["*"],AllowMethods=["GET","POST"]' \
    --output json)"
fi
FUNC_URL="$(jq -er '.FunctionUrl' <<<"$URL_CONFIG")"
AUTH_TYPE="$(jq -er '.AuthType' <<<"$URL_CONFIG")"

ensure_url_permission() {
  local statement="$1" action="$2" attempt
  shift 2
  for attempt in 1 2; do
    if aws lambda add-permission \
        --region "$REGION" --function-name "$NAME" \
        --statement-id "$statement" --action "$action" --principal "*" "$@" \
        >/dev/null 2>"$TMP_DIR/aws.err"; then
      return 0
    fi
    if ! grep -q '(ResourceConflictException)' "$TMP_DIR/aws.err"; then
      cat "$TMP_DIR/aws.err" >&2
      return 1
    fi
    # A duplicate statement ID alone does not establish public URL access.
    if aws lambda get-policy --region "$REGION" --function-name "$NAME" --query Policy --output text |
        jq -e --arg sid "$statement" --arg action "$action" '
          any(.Statement[];
            .Sid == $sid and .Action == $action and .Effect == "Allow" and .Principal == "*"
            and (if $action == "lambda:InvokeFunctionUrl" then
              .Condition.StringEquals["lambda:FunctionUrlAuthType"] == "NONE"
            else
              (.Condition.Bool["lambda:InvokedViaFunctionUrl"] | tostring) == "true"
            end))
        ' >/dev/null; then
      return 0
    fi
    if [[ "$attempt" == 1 ]]; then
      aws lambda wait function-updated-v2 --region "$REGION" --function-name "$NAME"
    fi
  done
  echo "Error: could not verify public URL permission '$statement' for $action" >&2
  return 1
}

if [[ "$AUTH_TYPE" == NONE ]]; then
  ensure_url_permission FunctionURLAllowPublicAccess lambda:InvokeFunctionUrl --function-url-auth-type NONE
  ensure_url_permission FunctionURLAllowInvokeAction lambda:InvokeFunction --invoked-via-function-url
fi

FUNC_URL="${FUNC_URL%/}"
echo ""
echo "cogzilla is live on AWS Lambda!"
echo "  Demo page:  ${FUNC_URL}/"
echo "  Health:     ${FUNC_URL}/healthz"
echo "  Tile URL:   ${FUNC_URL}/cog/tiles/WebMercatorQuad/{z}/{x}/{y}.png?url=s3://..."
echo ""
if [[ "$AUTH_TYPE" == NONE ]]; then
  echo "Quick smoke test:"
  echo "  curl -i ${FUNC_URL}/healthz"
else
  echo "This Function URL requires IAM-signed requests."
fi

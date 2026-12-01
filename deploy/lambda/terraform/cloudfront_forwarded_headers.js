// CloudFront Function (viewer-request, cloudfront-js-2.0).
//
// CloudFront rewrites the origin Host header to the Lambda Function URL
// hostname (required for Lambda TLS/routing). Copying the viewer's Host into
// X-Forwarded-Host lets Cogzilla emit viewer-facing TileJSON and OGC links for
// both default *.cloudfront.net domains and custom CNAME aliases.
function handler(event) {
  var request = event.request;
  var headers = request.headers;

  if (headers.host && headers.host.value) {
    headers['x-forwarded-host'] = { value: headers.host.value };
  }

  if (!headers['x-forwarded-proto'] || !headers['x-forwarded-proto'].value) {
    headers['x-forwarded-proto'] = { value: 'https' };
  }

  return request;
}

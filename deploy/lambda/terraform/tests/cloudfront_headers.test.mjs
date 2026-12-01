import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const terraformDir = path.resolve(__dirname, '..');
const fnPath = path.join(terraformDir, 'cloudfront_forwarded_headers.js');
const mainTfPath = path.join(terraformDir, 'main.tf');

function loadHandler() {
  const code = fs.readFileSync(fnPath, 'utf8');
  const context = vm.createContext({});
  vm.runInContext(code, context, { filename: fnPath });
  assert.equal(typeof context.handler, 'function', 'handler(event) must be defined');
  return context.handler;
}

test('CloudFront Function copies viewer Host to x-forwarded-host and defaults x-forwarded-proto to https', () => {
  const handler = loadHandler();
  const req = handler({
    request: {
      uri: '/cog/WebMercatorQuad/tilejson.json',
      headers: {
        host: { value: 'd111111abcdef8.cloudfront.net' },
        accept: { value: 'application/json' },
      },
    },
  });

  assert.equal(req.headers['x-forwarded-host'].value, 'd111111abcdef8.cloudfront.net');
  assert.equal(req.headers['x-forwarded-proto'].value, 'https');
  assert.equal(req.headers.host.value, 'd111111abcdef8.cloudfront.net');
  assert.equal(req.headers.accept.value, 'application/json');
});

test('CloudFront Function works with custom CNAME alias and overwrites spoofed x-forwarded-host', () => {
  const handler = loadHandler();
  const req = handler({
    request: {
      uri: '/ogc/tiles',
      headers: {
        host: { value: 'tiles.example.com' },
        'x-forwarded-host': { value: 'evil.example.org' },
      },
    },
  });

  assert.equal(req.headers['x-forwarded-host'].value, 'tiles.example.com');
  assert.equal(req.headers['x-forwarded-proto'].value, 'https');
});

test('CloudFront Function preserves existing x-forwarded-proto and handles missing host gracefully', () => {
  const handler = loadHandler();
  const req = handler({
    request: {
      uri: '/colorMaps/viridis',
      headers: {
        'x-forwarded-proto': { value: 'https' },
        accept: { value: 'image/png' },
      },
    },
  });

  assert.equal(req.headers['x-forwarded-host'], undefined);
  assert.equal(req.headers['x-forwarded-proto'].value, 'https');
  assert.equal(req.headers.accept.value, 'image/png');
});

test('Terraform cache policy whitelists Accept for content-negotiated caching (#1153)', () => {
  const tf = fs.readFileSync(mainTfPath, 'utf8');
  const cachePolicyMatch = tf.match(
    /resource "aws_cloudfront_cache_policy" "cogzilla" \{[\s\S]*?\n\}/
  );
  assert.ok(cachePolicyMatch, 'aws_cloudfront_cache_policy.cogzilla block must exist');
  const block = cachePolicyMatch[0];

  assert.match(block, /header_behavior\s*=\s*"whitelist"/);
  assert.match(block, /items\s*=\s*\[\s*"Accept"\s*\]/);
});

test('Terraform origin request policy forwards X-Forwarded-Host and X-Forwarded-Proto without Host (#1152)', () => {
  const tf = fs.readFileSync(mainTfPath, 'utf8');
  const orpMatch = tf.match(
    /resource "aws_cloudfront_origin_request_policy" "cogzilla" \{[\s\S]*?\n\}/
  );
  assert.ok(orpMatch, 'aws_cloudfront_origin_request_policy.cogzilla block must exist');
  const block = orpMatch[0];

  assert.match(block, /cookie_behavior\s*=\s*"none"/);
  assert.match(block, /header_behavior\s*=\s*"whitelist"/);
  assert.match(block, /items\s*=\s*\[\s*"X-Forwarded-Host"\s*,\s*"X-Forwarded-Proto"\s*\]/);
  assert.match(block, /query_string_behavior\s*=\s*"all"/);
  assert.doesNotMatch(block, /"Host"/, 'Host must not be forwarded so Lambda Function URL routing works');
});

test('Terraform distribution attaches viewer-request function and origin request policy (#1152)', () => {
  const tf = fs.readFileSync(mainTfPath, 'utf8');

  const fnMatch = tf.match(
    /resource "aws_cloudfront_function" "forwarded_headers" \{[\s\S]*?\n\}/
  );
  assert.ok(fnMatch, 'aws_cloudfront_function.forwarded_headers block must exist');
  assert.match(fnMatch[0], /runtime\s*=\s*"cloudfront-js-2\.0"/);
  assert.match(fnMatch[0], /publish\s*=\s*true/);
  assert.match(fnMatch[0], /cloudfront_forwarded_headers\.js/);

  const distMatch = tf.match(
    /resource "aws_cloudfront_distribution" "cogzilla" \{[\s\S]*?\n\}/
  );
  assert.ok(distMatch, 'aws_cloudfront_distribution.cogzilla block must exist');
  const dist = distMatch[0];
  assert.match(dist, /cache_policy_id\s*=\s*aws_cloudfront_cache_policy\.cogzilla\[0\]\.id/);
  assert.match(
    dist,
    /origin_request_policy_id\s*=\s*aws_cloudfront_origin_request_policy\.cogzilla\[0\]\.id/
  );
  assert.match(dist, /event_type\s*=\s*"viewer-request"/);
  assert.match(dist, /function_arn\s*=\s*aws_cloudfront_function\.forwarded_headers\[0\]\.arn/);
});

import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, expect, it, vi, afterEach } from "vitest";
import { formatMetricsMarkdown, loadMetricsPushToken, pushMetrics } from "../src/metrics.js";
import type { ReviewMetrics } from "../src/types.js";

const baseMetrics: ReviewMetrics = {
  inputTokens: 300,
  outputTokens: 50,
  cacheReadTokens: 700,
  cacheWriteTokens: 125,
  totalTokens: 1175,
  cost: 0.0123,
  turns: 4,
  toolCalls: 9,
  durationSeconds: 42,
  reviewMode: "snapshot",
  reasoningEffort: "high",
  diffFiles: 2,
  diffAdditions: 7,
  diffDeletions: 3,
  diffBytes: 2048,
  reused: false,
};

describe("review coverage", () => {
  it("distinguishes excluded and unseen files and reports mode, time and cost", () => {
    const report = formatMetricsMarkdown({
      ...baseMetrics,
      reviewMode: "incremental",
      coverage: { full: 3, partial: 2, unseen: 4, excluded: 1, contextFiles: 1 },
    });
    expect(report).toContain("incremental · 10 changed files");
    expect(report).toContain("3 supplied in full · 2 partial · 4 unseen · 1 excluded");
    expect(report).toContain("1 other file inspected");
    expect(report).toContain("42s");
    expect(report).toContain("$0.0123");
  });

  it("marks missing coverage as unavailable on a cache hit", () => {
    const report = formatMetricsMarkdown({ ...baseMetrics, reused: true, reviewMode: "reused" });
    expect(report).toContain("unavailable for this cached review");
    expect(report).not.toContain("0 changed files");
  });
});

describe("pushMetrics", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("pushes cache write tokens, cache hit ratio, findings by priority, and labels", async () => {
    const mockFetch = vi.fn(async () => new Response("", { status: 202 }));
    vi.stubGlobal("fetch", mockFetch);

    await pushMetrics({
      pushgatewayUrl: "https://pushgateway.example.com/",
      metrics: baseMetrics,
      findings: [{ priority: 1 }, { priority: 2 }, { priority: 2 }],
      labels: {
        platform: "gitlab",
        model: "anthropic/claude",
        verdict: "incorrect",
        project: "acme/web-app",
        mr_iid: "732",
      },
    });

    expect(mockFetch).toHaveBeenCalledWith(
      "https://pushgateway.example.com/metrics/job/hodor",
      expect.objectContaining({ method: "POST" }),
    );
    const body = String(mockFetch.mock.calls[0]?.[1]?.body);
    expect(body).toContain("hodor_review_cache_write_tokens_total");
    expect(body).toContain("hodor_review_cache_write_tokens_total{platform=\"gitlab\",model=\"anthropic/claude\",verdict=\"incorrect\",project=\"acme/web-app\",mr_iid=\"732\"} 125");
    expect(body).toContain("hodor_review_cache_hit_ratio{platform=\"gitlab\",model=\"anthropic/claude\",verdict=\"incorrect\",project=\"acme/web-app\",mr_iid=\"732\"} 0.7");
    expect(body).toContain("hodor_review_findings_total{platform=\"gitlab\",model=\"anthropic/claude\",verdict=\"incorrect\",project=\"acme/web-app\",mr_iid=\"732\",priority=\"P0\"} 0");
    expect(body).toContain("hodor_review_findings_total{platform=\"gitlab\",model=\"anthropic/claude\",verdict=\"incorrect\",project=\"acme/web-app\",mr_iid=\"732\",priority=\"P1\"} 1");
    expect(body).toContain("hodor_review_findings_total{platform=\"gitlab\",model=\"anthropic/claude\",verdict=\"incorrect\",project=\"acme/web-app\",mr_iid=\"732\",priority=\"P2\"} 2");
    expect(body).toContain("hodor_review_findings_total{platform=\"gitlab\",model=\"anthropic/claude\",verdict=\"incorrect\",project=\"acme/web-app\",mr_iid=\"732\",priority=\"P3\"} 0");
    expect(body).toContain("hodor_review_diff_files{platform=\"gitlab\",model=\"anthropic/claude\",verdict=\"incorrect\",project=\"acme/web-app\",mr_iid=\"732\"} 2");
    expect(body).toContain("hodor_review_diff_additions{platform=\"gitlab\",model=\"anthropic/claude\",verdict=\"incorrect\",project=\"acme/web-app\",mr_iid=\"732\"} 7");
    expect(body).toContain("hodor_review_reused{platform=\"gitlab\",model=\"anthropic/claude\",verdict=\"incorrect\",project=\"acme/web-app\",mr_iid=\"732\"} 0");
  });

  it("emits zero cache hit ratio when there are no input tokens", async () => {
    const mockFetch = vi.fn(async () => new Response("", { status: 202 }));
    vi.stubGlobal("fetch", mockFetch);

    await pushMetrics({
      pushgatewayUrl: "https://pushgateway.example.com",
      metrics: { ...baseMetrics, inputTokens: 0, cacheReadTokens: 0 },
    });

    const body = String(mockFetch.mock.calls[0]?.[1]?.body);
    expect(body).toContain("hodor_review_cache_hit_ratio 0");
  });

  it("posts directly to VictoriaMetrics prometheus import endpoints", async () => {
    const mockFetch = vi.fn(async () => new Response("", { status: 202 }));
    vi.stubGlobal("fetch", mockFetch);

    await pushMetrics({
      pushgatewayUrl: "https://metrics.example.com/api/v1/import/prometheus",
      metrics: baseMetrics,
    });

    expect(mockFetch).toHaveBeenCalledWith(
      "https://metrics.example.com/api/v1/import/prometheus",
      expect.objectContaining({ method: "POST" }),
    );
  });

  it("sends a bearer token when one is given and none otherwise", async () => {
    const mockFetch = vi.fn(async () => new Response("", { status: 204 }));
    vi.stubGlobal("fetch", mockFetch);

    await pushMetrics({
      pushgatewayUrl: "https://metrics.example.com/api/v1/import/prometheus",
      bearerToken: "example-token",
      metrics: baseMetrics,
    });
    await pushMetrics({
      pushgatewayUrl: "https://metrics.example.com/api/v1/import/prometheus",
      metrics: baseMetrics,
    });

    const headers = mockFetch.mock.calls.map(([, init]) => (init as RequestInit).headers as Record<string, string>);
    expect(headers[0].Authorization).toBe("Bearer example-token");
    expect(headers[1]).not.toHaveProperty("Authorization");
  });
});

describe("loadMetricsPushToken", () => {
  const dir = mkdtempSync(join(tmpdir(), "hodor-push-token-"));
  afterEach(() => {
    rmSync(join(dir, "token"), { force: true });
  });

  it("reads a trimmed token for https and loopback URLs", () => {
    const file = join(dir, "token");
    writeFileSync(file, "example-token\n");
    expect(loadMetricsPushToken(file, "https://metrics.example.com/api/v1/import/prometheus")).toBe("example-token");
    expect(loadMetricsPushToken(file, "http://127.0.0.1:8428/api/v1/import/prometheus")).toBe("example-token");
  });

  it("refuses plain http to a remote host", () => {
    const file = join(dir, "token");
    writeFileSync(file, "example-token");
    expect(() => loadMetricsPushToken(file, "http://metrics.example.com/api/v1/import/prometheus")).toThrow(
      "requires an https --prometheus-push URL",
    );
  });

  it("names the file but never echoes its contents", () => {
    const file = join(dir, "token");
    writeFileSync(file, "two words");
    expect(() => loadMetricsPushToken(file, "https://metrics.example.com")).toThrow(
      `--prometheus-push-token-file ${file}: expected one token with no whitespace`,
    );
    expect(() => loadMetricsPushToken(join(dir, "missing"), "https://metrics.example.com")).toThrow("ENOENT");
  });
});

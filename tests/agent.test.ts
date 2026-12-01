import { describe, it, expect, vi } from "vitest";
import {
  buildSubmitReviewRecoveryPrompt,
  detectPlatform,
  filterEmbeddedDiff,
  getHodorReviewShaCandidates,
  parseReviewFromAssistantText,
  parsePrUrl,
} from "../src/agent.js";
import { formatMetricsMarkdown } from "../src/metrics.js";
import type { ReviewMetrics } from "../src/types.js";

// Mock the exec module at the module level
let capturedArgs: string[] = [];
let capturedExecCalls: string[][] = [];
vi.mock("../src/utils/exec.js", () => ({
  exec: vi.fn(async (_cmd: string, args: string[]) => {
    capturedArgs = args;
    capturedExecCalls.push(args);
    if (args.includes("POST") && args.some((arg) => arg.endsWith("/notes"))) {
      return { stdout: JSON.stringify({ id: 500 }), stderr: "" };
    }
    return { stdout: "", stderr: "" };
  }),
  execJson: vi.fn(async (_cmd: string, args: string[]) => {
    if (args.includes("user")) return { id: 7, username: "hodor-bot" };
    return {
      diff_refs: {
        base_sha: "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        head_sha: "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
        start_sha: "cccccccccccccccccccccccccccccccccccccccc",
      },
    };
  }),
}));

describe("detectPlatform", () => {
  it.each([
    ["https://github.com/foo/bar/pull/42", "github"],
    ["https://gitlab.com/foo/bar/-/merge_requests/3", "gitlab"],
    ["https://gitlab.example.dev/group/repo/-/merge_requests/19", "gitlab"],
    ["https://gitea.example.com/foo/bar/pulls/5", "gitea"],
    ["https://codeberg.org/foo/bar/pulls/10", "gitea"],
    ["https://forgejo.example.org/foo/bar/pulls/1", "gitea"],
    ["https://code.mycompany.com/team/project/pulls/77", "gitea"],
  ] as const)("detects platform for %s", (url, expected) => {
    expect(detectPlatform(url)).toBe(expected);
  });

  it("throws on unrecognized platform", () => {
    expect(() => detectPlatform("https://bitbucket.org/foo/bar/pull-requests/1")).toThrow(
      /Cannot detect platform/,
    );
  });
});

describe("parsePrUrl", () => {
  it("parses GitHub PR URL", () => {
    const result = parsePrUrl("https://github.com/octo/hoDor/pull/123");
    expect(result.owner).toBe("octo");
    expect(result.repo).toBe("hoDor");
    expect(result.prNumber).toBe(123);
    expect(result.host).toBe("github.com");
  });

  it("parses GitLab MR URL with subgroups", () => {
    const url =
      "https://gitlab.example.com/org/security/tools/hodor/-/merge_requests/99";
    const result = parsePrUrl(url);
    expect(result.owner).toBe("org/security/tools");
    expect(result.repo).toBe("hodor");
    expect(result.prNumber).toBe(99);
    expect(result.host).toBe("gitlab.example.com");
  });

  it("parses Gitea PR URL", () => {
    const result = parsePrUrl("https://gitea.example.com/acme/widget/pulls/42");
    expect(result.owner).toBe("acme");
    expect(result.repo).toBe("widget");
    expect(result.prNumber).toBe(42);
    expect(result.host).toBe("gitea.example.com");
  });

  it("parses Codeberg PR URL", () => {
    const result = parsePrUrl("https://codeberg.org/user/repo/pulls/7");
    expect(result.owner).toBe("user");
    expect(result.repo).toBe("repo");
    expect(result.prNumber).toBe(7);
    expect(result.host).toBe("codeberg.org");
  });

  it("throws on invalid URL", () => {
    expect(() => parsePrUrl("https://gitlab.com/foo/bar/issues/1")).toThrow();
  });

  it("throws on non-numeric PR number", () => {
    expect(() => parsePrUrl("https://github.com/foo/bar/pull/abc")).toThrow(
      /Invalid PR number/,
    );
  });

  it("throws on non-numeric MR number", () => {
    expect(() =>
      parsePrUrl("https://gitlab.com/foo/bar/-/merge_requests/xyz"),
    ).toThrow(/Invalid MR number/);
  });

  it("throws on non-numeric Gitea PR number", () => {
    expect(() =>
      parsePrUrl("https://gitea.example.com/foo/bar/pulls/abc"),
    ).toThrow(/Invalid PR number/);
  });
});

describe("formatMetricsMarkdown", () => {
  it("includes expected fields", () => {
    const metrics: ReviewMetrics = {
      inputTokens: 1000,
      outputTokens: 80,
      cacheReadTokens: 900,
      cacheWriteTokens: 125,
      totalTokens: 1080,
      cost: 1.2345,
      turns: 3,
      toolCalls: 8,
      durationSeconds: 125,
    };

    const markdown = formatMetricsMarkdown(metrics);

    expect(markdown).toContain("**Review metrics:**");
    expect(markdown).toContain("3 turns · 8 tool calls · 2m 5s");
    expect(markdown).toContain("`1.9K` input");
    expect(markdown).toContain("`900` cached (47%)");
    expect(markdown).toContain("`125` cache write");
    expect(markdown).toContain("`80` output");
    expect(markdown).toContain("`$1.2345`");
  });

  it("omits cache when zero", () => {
    const metrics: ReviewMetrics = {
      inputTokens: 500,
      outputTokens: 100,
      cacheReadTokens: 0,
      cacheWriteTokens: 0,
      totalTokens: 600,
      cost: 0,
      turns: 1,
      toolCalls: 2,
      durationSeconds: 30,
    };

    const markdown = formatMetricsMarkdown(metrics);

    expect(markdown).not.toContain("cached");
    expect(markdown).not.toContain("Cost");
  });
});

describe("submit_review recovery helpers", () => {
  it("parses a valid review JSON object from assistant text", () => {
    const review = parseReviewFromAssistantText(`
The review is:
\`\`\`json
{
  "findings": [],
  "overall_correctness": "patch is correct",
  "overall_explanation": "No production issues were found."
}
\`\`\`
`);

    expect(review).toEqual({
      findings: [],
      overall_correctness: "patch is correct",
      overall_explanation: "No production issues were found.",
    });
  });

  it("rejects prose that is not a structured review payload", () => {
    expect(parseReviewFromAssistantText("I found no issues.")).toBeNull();
  });

  it("rejects JSON that fails the submit_review schema", () => {
    const review = parseReviewFromAssistantText(JSON.stringify({
      findings: [
        {
          title: "[P1] Missing null guard",
          body: "This crashes when the API returns a null payload.",
          priority: 1,
          code_location: {
            absolute_file_path: "/workspace/src/api.ts",
            line_range: { start: "12", end: 14 },
          },
        },
      ],
      overall_correctness: "patch is incorrect",
      overall_explanation: "The change introduces a crash on a valid error path.",
    }));

    expect(review).toBeNull();
  });

  it("marks the final recovery prompt as mandatory", () => {
    const prompt = buildSubmitReviewRecoveryPrompt(2, 2);

    expect(prompt).toContain("without a valid `submit_review` tool call");
    expect(prompt).toContain("final automatic recovery attempt");
  });
});

describe("postReviewComment", () => {
  it("appends model and metrics footer", async () => {
    // postReviewComment uses the mocked exec from module level
    capturedExecCalls = [];
    const { postReviewComment } = await import("../src/agent.js");

    const result = await postReviewComment({
      prUrl: "https://github.com/foo/bar/pull/42",
      reviewText: "Review body",
      model: "openai/gpt-5",
      metricsFooter: "**Review Metrics**\n- Total: `123`",
    });

    expect(result.success).toBe(true);
    const bodyIndex = capturedArgs.indexOf("--body");
    const capturedBody = bodyIndex >= 0 ? capturedArgs[bodyIndex + 1] : "";
    expect(capturedBody).toContain("- Model: `openai/gpt-5`");
    expect(capturedBody).toContain("**Review Metrics**");
    expect(capturedBody).toContain("<details>");
    expect(capturedBody).toContain("</details>");
  });
});

describe("postReviewStructured", () => {
  it("does not delete old Hodor comments in hybrid mode", async () => {
    capturedExecCalls = [];
    const { postReviewStructured } = await import("../src/agent.js");

    const result = await postReviewStructured({
      prUrl: "https://gitlab.example.com/acme/app/-/merge_requests/42",
      review: {
        findings: [],
        overall_correctness: "patch is correct",
        overall_explanation: "No issues found.",
      },
      reviewStyle: "hybrid",
      headSha: "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
    });

    expect(result.success).toBe(true);
    const flattenedArgs = capturedExecCalls.flat();
    expect(flattenedArgs.some((arg) => arg.includes("/notes?per_page="))).toBe(true);
    expect(flattenedArgs).not.toContain("DELETE");
  });
});

const SHA_OLD = "1111111111111111111111111111111111111111";
const SHA_MID = "2222222222222222222222222222222222222222";
const SHA_NEW = "3333333333333333333333333333333333333333";

describe("getHodorReviewShaCandidates", () => {
  it("sorts Hodor review markers newest first by created_at", () => {
    const shas = getHodorReviewShaCandidates([
      {
        body: `<!-- hodor:sha:${SHA_NEW} -->\nlatest`,
        created_at: "2026-05-13T15:44:51.465+05:30",
        provenance: "hodor",
      },
      {
        body: `<!-- hodor:sha:${SHA_MID} -->\nmid`,
        created_at: "2026-04-29T11:46:20.334+05:30",
        provenance: "hodor",
      },
      {
        body: `<!-- hodor:sha:${SHA_OLD} -->\noldest`,
        created_at: "2026-04-01T15:08:12.964+05:30",
        provenance: "hodor",
      },
    ]);

    expect(shas).toEqual([SHA_NEW, SHA_MID, SHA_OLD]);
  });

  it("uses updated_at when a rolling summary keeps its original creation time", () => {
    const shas = getHodorReviewShaCandidates([
      {
        body: `<!-- hodor:sha:${SHA_NEW} -->\nrolling`,
        created_at: "2026-04-01T15:44:51.465+05:30",
        provenance: "hodor",
        updated_at: "2026-05-13T15:44:51.465+05:30",
      },
      {
        body: `<!-- hodor:sha:${SHA_OLD} -->\nlegacy`,
        created_at: "2026-05-01T15:44:51.465+05:30",
        provenance: "hodor",
        updated_at: "2026-05-01T15:44:51.465+05:30",
      },
    ]);

    expect(shas).toEqual([SHA_NEW, SHA_OLD]);
  });

  it("does not let API order make the oldest review win", () => {
    const shas = getHodorReviewShaCandidates([
      {
        body: `<!-- hodor:sha:${SHA_OLD} -->\noldest`,
        created_at: "2026-04-01T15:08:12.964+05:30",
        provenance: "hodor",
      },
      {
        body: `<!-- hodor:sha:${SHA_NEW} -->\nlatest`,
        created_at: "2026-05-13T15:44:51.465+05:30",
        provenance: "hodor",
      },
    ]);

    expect(shas).toEqual([SHA_NEW, SHA_OLD]);
  });

  it("deduplicates repeated review markers", () => {
    const shas = getHodorReviewShaCandidates([
      {
        body: `<!-- hodor:sha:${SHA_NEW} -->\nlatest`,
        created_at: "2026-05-13T15:44:51.465+05:30",
        provenance: "hodor",
      },
      {
        body: `<!-- hodor:sha:${SHA_NEW} -->\nduplicate`,
        created_at: "2026-05-13T15:44:52.465+05:30",
        provenance: "hodor",
      },
    ]);

    expect(shas).toEqual([SHA_NEW]);
  });
});

const DIFF_HEADER = (path: string) =>
  `diff --git a/${path} b/${path}\nindex abc..def 100644\n--- a/${path}\n+++ b/${path}\n@@ -1,1 +1,1 @@\n-old\n+new\n`;

describe("filterEmbeddedDiff", () => {
  it("passes through a diff with no skippable files", () => {
    const raw = DIFF_HEADER("src/main.go") + DIFF_HEADER("src/util.go");
    const { filtered, skippedFiles } = filterEmbeddedDiff(raw);
    expect(skippedFiles).toEqual([]);
    expect(filtered).toBe(raw);
  });

  it("strips testdata/ files", () => {
    const raw = DIFF_HEADER("src/main.go") + DIFF_HEADER("testdata/fixtures/input.json") + DIFF_HEADER("pkg/testdata/results.md");
    const { filtered, skippedFiles } = filterEmbeddedDiff(raw);
    expect(skippedFiles).toEqual(["testdata/fixtures/input.json", "pkg/testdata/results.md"]);
    expect(filtered).toBe(DIFF_HEADER("src/main.go"));
  });

  it("strips common lockfiles", () => {
    const raw = DIFF_HEADER("package.json") + DIFF_HEADER("package-lock.json") + DIFF_HEADER("go.sum") + DIFF_HEADER("yarn.lock");
    const { filtered, skippedFiles } = filterEmbeddedDiff(raw);
    expect(skippedFiles).toEqual(["package-lock.json", "go.sum", "yarn.lock"]);
    expect(filtered).toBe(DIFF_HEADER("package.json"));
  });

  it("strips .md and .mdx files", () => {
    const raw = DIFF_HEADER("README.md") + DIFF_HEADER("docs/guide.mdx") + DIFF_HEADER("src/app.ts");
    const { filtered, skippedFiles } = filterEmbeddedDiff(raw);
    expect(skippedFiles).toEqual(["README.md", "docs/guide.mdx"]);
    expect(filtered).toBe(DIFF_HEADER("src/app.ts"));
  });

  it("keeps automatic guidance changes, including renames into guidance files", () => {
    const rename = "diff --git a/rules.md b/AGENTS.md\nrename from rules.md\nrename to AGENTS.md\n";
    const raw = DIFF_HEADER("AGENTS.md") + DIFF_HEADER("src/CLAUDE.md") + rename + DIFF_HEADER("README.md");
    const { filtered, skippedFiles } = filterEmbeddedDiff(raw);
    expect(skippedFiles).toEqual(["README.md"]);
    expect(filtered).toContain(DIFF_HEADER("AGENTS.md"));
    expect(filtered).toContain(DIFF_HEADER("src/CLAUDE.md"));
    expect(filtered).toContain(rename);
  });

  it("strips generated, vendor, minified, snapshot, and additional lockfiles", () => {
    const raw =
      DIFF_HEADER("src/handler.go") +
      DIFF_HEADER("proto/order.pb.go") +
      DIFF_HEADER("py/order_pb2.py") +
      DIFF_HEADER("src/api.generated.ts") +
      DIFF_HEADER("src/types.gen.ts") +
      DIFF_HEADER("vendor/pkg/lib.go") +
      DIFF_HEADER("dist/app.min.js") +
      DIFF_HEADER("tests/__snapshots__/ui.snap") +
      DIFF_HEADER("bun.lock") +
      DIFF_HEADER("uv.lock");
    const { filtered, skippedFiles } = filterEmbeddedDiff(raw);
    expect(skippedFiles).toEqual([
      "proto/order.pb.go",
      "py/order_pb2.py",
      "src/api.generated.ts",
      "src/types.gen.ts",
      "vendor/pkg/lib.go",
      "dist/app.min.js",
      "tests/__snapshots__/ui.snap",
      "bun.lock",
      "uv.lock",
    ]);
    expect(filtered).toBe(DIFF_HEADER("src/handler.go"));
  });

  it("handles empty diff", () => {
    const { filtered, skippedFiles } = filterEmbeddedDiff("");
    expect(skippedFiles).toEqual([]);
    expect(filtered).toBe("");
  });

  it("handles diff where all files are skipped", () => {
    const raw = DIFF_HEADER("go.sum") + DIFF_HEADER("testdata/case1.json");
    const { filtered, skippedFiles } = filterEmbeddedDiff(raw);
    expect(skippedFiles).toHaveLength(2);
    expect(filtered).toBe("");
  });
});

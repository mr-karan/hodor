import { describe, expect, it } from "vitest";
import type { HodorDiscussion } from "../src/gitlab.js";
import {
  buildFixCandidates,
  buildFixedReplyBody,
  findMatchingOpenDiscussion,
  getFindingFingerprint,
  getFixedMarker,
  isNearDuplicateFinding,
  MAX_PROMPT_FINDING_THREADS,
  mergeReviewStateFindings,
  resolveFixedThreads,
  selectFindingThreads,
  selectVerifiedFixes,
} from "../src/review-state.js";
import type { ReviewFinding } from "../src/types.js";

const currentFinding: ReviewFinding = {
  title: "[P1] Preserve authorization",
  body: "The new path skips the ownership check.",
  priority: 1,
  code_location: {
    absolute_file_path: "/workspace/src/app.ts",
    line_range: { start: 12, end: 13 },
  },
};

const oldFinding: ReviewFinding = {
  ...currentFinding,
  title: "[P2] Keep the archive schema in sync",
  priority: 2,
};

function discussion(
  finding: ReviewFinding,
  overrides: Partial<HodorDiscussion> = {},
): HodorDiscussion {
  const fingerprint = getFindingFingerprint(finding, "/workspace");
  return fingerprintDiscussion(fingerprint, finding.title, overrides);
}

function fingerprintDiscussion(
  fingerprint: string,
  title: string,
  overrides: Partial<HodorDiscussion> = {},
): HodorDiscussion {
  return {
    discussionId: `discussion-${fingerprint.slice(0, 12)}`,
    noteId: 1,
    body: `<!-- hodor-review -->\n<!-- hodor:finding:${fingerprint} -->\n**${title}**\n\nBody.`,
    resolved: false,
    filePath: "src/app.ts",
    line: 12,
    humanReplies: [],
    ...overrides,
  };
}

describe("mergeReviewStateFindings", () => {
  it("normalizes current finding paths and assigns canonical fingerprints", () => {
    const { open: [finding] } = mergeReviewStateFindings([currentFinding], [], "/workspace");

    expect(finding).toMatchObject({
      fingerprint: getFindingFingerprint(currentFinding, "/workspace"),
      filePath: "src/app.ts",
      lineRange: { start: 12, end: 13 },
    });
  });

  it("retains unresolved prior findings and excludes resolved threads", () => {
    const { open } = mergeReviewStateFindings(
      [],
      [discussion(oldFinding), discussion(currentFinding, { resolved: true, noteId: 2 })],
      "/workspace",
    );

    expect(open).toEqual([
      expect.objectContaining({
        title: oldFinding.title,
        priority: 2,
        filePath: "src/app.ts",
      }),
    ]);
  });

  it("prefers the current finding when an open thread has the same fingerprint", () => {
    const stale = discussion(currentFinding);
    stale.body = stale.body.replace("Body.", "Older explanation from the previous review.");

    const { open } = mergeReviewStateFindings([currentFinding], [stale], "/workspace");

    expect(open).toHaveLength(1);
    expect(open[0].body).toBe(currentFinding.body);
    expect(open[0].lineRange).toEqual({ start: 12, end: 13 });
  });

  it("counts unresolved earlier threads as open in every review mode", () => {
    const { open, fixedAwaiting } = mergeReviewStateFindings(
      [],
      [discussion(currentFinding)],
      "/workspace",
    );

    expect(open).toHaveLength(1);
    expect(fixedAwaiting).toBe(0);
  });

  it("honors human resolution when an identical-head review is reused", () => {
    const { open } = mergeReviewStateFindings(
      [currentFinding],
      [discussion(currentFinding, { resolved: true })],
      "/workspace",
      { suppressResolvedCurrent: true },
    );

    expect(open).toEqual([]);
  });

  it("moves a thread verified fixed in this review out of the open set", () => {
    const thread = discussion(oldFinding);
    const [candidate] = buildFixCandidates([thread]);

    const { open, fixedAwaiting } = mergeReviewStateFindings([], [thread], "/workspace", {
      resolvedFindingIds: [candidate.fingerprint],
    });

    expect(open).toEqual([]);
    expect(fixedAwaiting).toBe(1);
  });

  it("keeps a thread with a trusted fixed-reply out of the open set without a new claim", () => {
    const { open, fixedAwaiting } = mergeReviewStateFindings(
      [],
      [discussion(oldFinding, { fixedAtSha: "d".repeat(40) })],
      "/workspace",
    );

    expect(open).toEqual([]);
    expect(fixedAwaiting).toBe(1);
  });

  it("reopens a fixed thread when this review reports the same finding again", () => {
    const { open, fixedAwaiting } = mergeReviewStateFindings(
      [currentFinding],
      [discussion(currentFinding, { fixedAtSha: "d".repeat(40) })],
      "/workspace",
    );

    expect(open).toHaveLength(1);
    expect(open[0].fingerprint).toBe(getFindingFingerprint(currentFinding, "/workspace"));
    expect(fixedAwaiting).toBe(0);
  });

  it("deduplicates a reworded open finding on the same file and nearby lines", () => {
    const existing = discussion(
      {
        ...currentFinding,
        title: "[P1] Preserve row indices through the balance merge",
        code_location: { absolute_file_path: "/workspace/src/app.ts", line_range: { start: 66, end: 66 } },
      },
      { line: 66 },
    );
    const reworded: ReviewFinding = {
      ...currentFinding,
      title: "[P1] Preserve original row indices through the merge",
      code_location: { absolute_file_path: "/workspace/src/app.ts", line_range: { start: 66, end: 67 } },
    };
    const distinctSameLine: ReviewFinding = {
      ...currentFinding,
      title: "[P1] Guard null session token before lookup",
      code_location: { absolute_file_path: "/workspace/src/app.ts", line_range: { start: 66, end: 66 } },
    };
    const farAway: ReviewFinding = {
      ...reworded,
      code_location: { absolute_file_path: "/workspace/src/app.ts", line_range: { start: 120, end: 120 } },
    };

    expect(findMatchingOpenDiscussion(reworded, [existing], "/workspace")?.discussionId).toBe(existing.discussionId);
    expect(findMatchingOpenDiscussion(distinctSameLine, [existing], "/workspace")).toBeNull();
    expect(findMatchingOpenDiscussion(farAway, [existing], "/workspace")).toBeNull();
    expect(
      isNearDuplicateFinding(
        { filePath: "src/app.ts", lineRange: { start: 10, end: 10 }, title: "[P2] Move segment values to constants" },
        { filePath: "src/app.ts", line: 12, title: "[P3] Move segment values to constants instead of magic strings" },
      ),
    ).toBe(true);
    expect(
      isNearDuplicateFinding(
        { filePath: "src/auth.ts", lineRange: { start: 21, end: 21 }, title: "[P1] Reject tokens with wrong audience" },
        { filePath: "src/auth.ts", line: 20, title: "[P1] Reject tokens with expired timestamps" },
      ),
    ).toBe(false);

    const { open } = mergeReviewStateFindings([reworded], [existing], "/workspace");
    expect(open).toHaveLength(1);
    expect(open[0].title).toBe(reworded.title);
  });

  it("never lowers the open severity or hides a more severe report through a near-duplicate", () => {
    const p1 = discussion(
      { ...currentFinding, title: "[P1] Validate user session token signature", priority: 1 },
      { line: 12 },
    );
    const p3: ReviewFinding = {
      ...currentFinding,
      title: "[P3] Validate the user session token signature",
      priority: 3,
    };
    const { open } = mergeReviewStateFindings([p3], [p1], "/workspace");
    expect(open.map((finding) => finding.priority)).toEqual([1]);

    const p3Thread = discussion({ ...p3 }, { line: 12 });
    const p1Finding: ReviewFinding = { ...currentFinding, title: "[P1] Validate user session token signature" };
    expect(findMatchingOpenDiscussion(p1Finding, [p3Thread], "/workspace")).toBeNull();
  });

  it("does not match a reworded recurrence to a thread already confirmed fixed", () => {
    const fixed = discussion(
      { ...currentFinding, title: "[P1] Validate user session token signature" },
      { fixedAtSha: "a".repeat(40) },
    );
    const recurrence: ReviewFinding = { ...currentFinding, title: "[P1] Validate user session token before decode" };
    expect(findMatchingOpenDiscussion(recurrence, [fixed], "/workspace")).toBeNull();

    const { open, fixedAwaiting } = mergeReviewStateFindings([recurrence], [fixed], "/workspace");
    expect(open.map((finding) => finding.title)).toEqual([recurrence.title]);
    expect(fixedAwaiting).toBe(1);
  });

  it("keeps an open thread when a suppressed cached finding is its near-duplicate", () => {
    const resolvedFinding: ReviewFinding = { ...currentFinding, title: "[P1] Validate user session token signatures" };
    const resolved = discussion(resolvedFinding, { resolved: true, line: 13 });
    const open = discussion({ ...currentFinding, title: "[P1] Validate user session token signature" });

    const state = mergeReviewStateFindings([resolvedFinding], [resolved, open], "/workspace", {
      suppressResolvedCurrent: true,
    });
    expect(state.open.map((finding) => finding.title)).toEqual(["[P1] Validate user session token signature"]);
  });

  it("does not count a resolved thread as fixed-awaiting", () => {
    const thread = discussion(oldFinding, { resolved: true, fixedAtSha: "d".repeat(40) });

    expect(mergeReviewStateFindings([], [thread], "/workspace")).toEqual({ open: [], fixedAwaiting: 0 });
  });
});

describe("buildFixCandidates", () => {
  it("gives each open thread the first 8 hex of its fingerprint", () => {
    const thread = discussion(oldFinding);
    const fingerprint = getFindingFingerprint(oldFinding, "/workspace");

    expect(buildFixCandidates([thread])).toEqual([
      {
        id: fingerprint.slice(0, 8),
        fingerprint,
        discussionId: thread.discussionId,
        title: oldFinding.title,
        filePath: "src/app.ts",
      },
    ]);
  });

  it("lengthens colliding prefixes deterministically in steps of 4 hex", () => {
    const a = `12345678aaaa1${"0".repeat(51)}`;
    const b = `12345678aaaa2${"0".repeat(51)}`;
    const c = `12345678bbbb${"0".repeat(52)}`;
    const threads = [a, b, c].map((fingerprint) => fingerprintDiscussion(fingerprint, "[P2] Issue"));

    const ids = buildFixCandidates(threads).map((candidate) => candidate.id);
    const reversed = buildFixCandidates([...threads].reverse()).map((candidate) => candidate.id);

    expect(ids).toEqual(["12345678aaaa1000", "12345678aaaa2000", "12345678bbbb"]);
    expect([...reversed].reverse()).toEqual(ids);
  });

  it("makes ids unique against fixed threads too, so they map back to one thread", () => {
    const open = `abcdef01${"1".repeat(56)}`;
    const fixed = `abcdef01${"2".repeat(56)}`;
    const threads = [
      fingerprintDiscussion(open, "[P2] Open"),
      fingerprintDiscussion(fixed, "[P2] Fixed", { fixedAtSha: "d".repeat(40) }),
    ];

    expect(buildFixCandidates(threads).map((candidate) => candidate.id)).toEqual(["abcdef011111"]);
  });

  it("gives no id to open threads that share a full fingerprint", () => {
    const fingerprint = "a".repeat(64);
    const threads = [
      fingerprintDiscussion(fingerprint, "[P2] Same", { discussionId: "one" }),
      fingerprintDiscussion(fingerprint, "[P2] Same", { discussionId: "two" }),
    ];

    expect(buildFixCandidates(threads)).toEqual([]);
    expect(resolveFixedThreads(["aaaaaaaa"], threads).size).toBe(0);
  });

  it("excludes resolved threads and threads already marked fixed", () => {
    const threads = [
      discussion(oldFinding, { resolved: true }),
      discussion(currentFinding, { fixedAtSha: "d".repeat(40) }),
    ];

    expect(buildFixCandidates(threads)).toEqual([]);
  });
});

describe("selectVerifiedFixes", () => {
  const threads = [
    discussion(oldFinding),
    discussion(currentFinding, { filePath: "src/other.ts" }),
  ];
  const candidates = buildFixCandidates(threads);
  const [inDiff, outsideDiff] = candidates;

  it("accepts a presented id on a changed file that was not reported again", () => {
    expect(
      selectVerifiedFixes([inDiff.id], candidates, {
        changedFiles: ["src/app.ts"],
        currentFingerprints: new Set(),
      }),
    ).toEqual({ accepted: [inDiff.fingerprint], rejected: [] });
  });

  it("accepts full fingerprints and rejects unknown ids, uninspected files, and duplicate aliases", () => {
    const result = selectVerifiedFixes(
      ["deadbeef", inDiff.fingerprint, outsideDiff.id, inDiff.id, inDiff.id],
      candidates,
      { changedFiles: ["src/app.ts"], currentFingerprints: new Set() },
    );

    expect(result).toEqual({
      accepted: [inDiff.fingerprint],
      rejected: [
        { id: "deadbeef", reason: "unknown id" },
        { id: outsideDiff.id, reason: "thread file not inspected" },
        { id: inDiff.id, reason: "duplicate id" },
        { id: inDiff.id, reason: "duplicate id" },
      ],
    });
  });

  it("accepts an out-of-diff fix only after its code was read", () => {
    const result = selectVerifiedFixes([` ${outsideDiff.fingerprint.toUpperCase()} `], candidates, {
      changedFiles: [],
      inspectedFiles: new Set(["src/other.ts"]),
      currentFingerprints: new Set(),
    });
    expect(result).toEqual({ accepted: [outsideDiff.fingerprint], rejected: [] });
  });

  it("rejects a full fingerprint for a candidate omitted from the prompt", () => {
    expect(selectVerifiedFixes([outsideDiff.fingerprint], [inDiff], {
      changedFiles: ["src/other.ts"],
      currentFingerprints: new Set(),
    }).rejected).toEqual([{ id: outsideDiff.fingerprint, reason: "unknown id" }]);
  });

  it("accepts ids wrapped with [id:...] or id: prefixes", () => {
    expect(
      selectVerifiedFixes([`[id:${inDiff.id}]`], candidates, {
        changedFiles: ["src/app.ts"],
        currentFingerprints: new Set(),
      }),
    ).toEqual({ accepted: [inDiff.fingerprint], rejected: [] });
  });

  it("drops an id whose finding this review reported again", () => {
    const result = selectVerifiedFixes([inDiff.id], candidates, {
      changedFiles: ["src/app.ts"],
      currentFingerprints: new Set([inDiff.fingerprint]),
    });

    expect(result).toEqual({
      accepted: [],
      rejected: [{ id: inDiff.id, reason: "re-reported in this review" }],
    });
  });
});

describe("fixed-reply markers", () => {
  it("round-trips the fingerprint and head SHA", () => {
    const fingerprint = "a".repeat(64);
    const sha = "0123456789abcdef0123456789abcdef01234567";
    const body = buildFixedReplyBody(fingerprint, sha);

    expect(body).toBe(
      "<!-- hodor-review -->\n" +
        `<!-- hodor:fixed:${fingerprint}:${sha} -->\n` +
        "Fixed in `01234567`. Resolve this thread if you agree.",
    );
    expect(getFixedMarker(body)).toEqual({ fingerprint, sha });
  });
});

describe("selectFindingThreads", () => {
  it("shows open threads first, then resolved threads newest first, with human replies", () => {
    const open = discussion(oldFinding, {
      humanReplies: [
        { author: "alice", body: "👍" },
        { author: "alice", body: "+1" },
        { author: "bob", body: "working on it" },
      ],
    });
    const olderResolved = discussion(currentFinding, {
      discussionId: "older",
      resolved: true,
      resolvedBy: "carol",
      updatedAt: "2026-09-01T00:00:00Z",
    });
    const newerResolved = fingerprintDiscussion("b".repeat(64), "[P3] Naming", {
      resolved: true,
      resolvedBy: "dave",
      updatedAt: "2026-09-20T00:00:00Z",
      humanReplies: [
        { author: "dave", body: "one" },
        { author: "dave", body: "two" },
        { author: "dave", body: "false positive" },
      ],
    });
    const threads = [olderResolved, newerResolved, open];

    const selected = selectFindingThreads(threads, buildFixCandidates(threads));

    expect(selected).toEqual([
      {
        fixId: getFindingFingerprint(oldFinding, "/workspace").slice(0, 8),
        title: oldFinding.title,
        filePath: "src/app.ts",
        body: "Body.",
        line: 12,
        status: "open",
        replies: [{ author: "bob", body: "working on it" }],
      },
      {
        title: "[P3] Naming",
        filePath: "src/app.ts",
        status: "resolved",
        resolvedBy: "dave",
        replies: [
          { author: "dave", body: "two" },
          { author: "dave", body: "false positive" },
        ],
      },
      {
        title: currentFinding.title,
        filePath: "src/app.ts",
        status: "resolved",
        resolvedBy: "carol",
        replies: [],
      },
    ]);
  });

  it("gives fix ids to open candidates outside the incremental diff", () => {
    const thread = discussion(oldFinding, { filePath: "src/other.ts" });

    const [selected] = selectFindingThreads([thread], buildFixCandidates([thread]));

    expect(selected.status).toBe("open");
    expect(selected.fixId).toBe(getFindingFingerprint(oldFinding, "/workspace").slice(0, 8));
  });

  it("marks threads with a trusted fixed-reply as fixed without an id", () => {
    const thread = discussion(oldFinding, { fixedAtSha: "d".repeat(40) });

    const [selected] = selectFindingThreads([thread], buildFixCandidates([thread]));

    expect(selected).toMatchObject({ status: "fixed" });
    expect(selected.fixId).toBeUndefined();
  });

  it("keeps at most 15 threads and prefers open ones", () => {
    const resolved = Array.from({ length: 20 }, (_, index) =>
      fingerprintDiscussion(index.toString(16).padStart(2, "0").repeat(32), `[P3] Resolved ${index}`, {
        resolved: true,
        updatedAt: new Date(Date.UTC(2026, 8, index + 1)).toISOString(),
      }),
    );
    const open = fingerprintDiscussion("f".repeat(64), "[P1] Still open");
    const threads = [...resolved, open];

    const selected = selectFindingThreads(threads, buildFixCandidates(threads));

    expect(MAX_PROMPT_FINDING_THREADS).toBe(15);
    expect(selected).toHaveLength(15);
    expect(selected[0].title).toBe("[P1] Still open");
    expect(selected[1].title).toBe("[P3] Resolved 19");
    expect(selected[14].title).toBe("[P3] Resolved 6");
  });
});

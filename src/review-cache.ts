import { createHash } from "node:crypto";
import { gzipSync, gunzipSync } from "node:zlib";
import { Type } from "typebox";
import { Value } from "typebox/value";
import { validateReviewOutput } from "./review.js";
import { relativizeWorkspacePath } from "./utils/path.js";
import type {
  Platform,
  ReviewCoverage,
  ReviewFinding,
  ReviewOutput,
  TrustedHodorNote,
  UntrustedNote,
} from "./types.js";

// Bumped when the review prompt or cache key changes, so older markers never match.
export const REVIEW_PROMPT_VERSION = "2026-12-01.2";

const CACHE_MARKER_RE = /<!--\s*hodor:cache:v1:([A-Za-z0-9_-]+)\s*-->/;

interface ReviewCachePayload {
  key: string;
  review: ReviewOutput;
  coverage?: ReviewCoverage;
}

const COUNT = Type.Integer({ minimum: 0, maximum: Number.MAX_SAFE_INTEGER });
const COVERAGE_SCHEMA = Type.Object({
  full: COUNT, partial: COUNT, unseen: COUNT, excluded: COUNT, contextFiles: COUNT,
}, { additionalProperties: false });

/** The MR/PR a cached review belongs to and the diff range it covered. */
export interface ReviewCacheScope {
  platform: Platform;
  host: string;
  projectPath: string;
  reviewNumber: number;
  targetBranch: string;
  /** Commit the target side of the review diff is computed against. */
  baseSha: string;
}

export function getReviewCacheKey(opts: {
  scope: ReviewCacheScope;
  headSha: string;
  model: string;
  requestedReasoningEffort?: string;
  instructions?: readonly string[];
  focus?: string | null;
  guidanceSnapshotSha: string;
  /** Participant comments affect fix verification even when HEAD is unchanged. */
  humanNotes?: readonly UntrustedNote[];
}): string {
  const { scope } = opts;
  return createHash("sha256")
    .update(JSON.stringify({
      version: REVIEW_PROMPT_VERSION,
      platform: scope.platform,
      host: scope.host.toLowerCase(),
      projectPath: scope.projectPath,
      reviewNumber: scope.reviewNumber,
      targetBranch: scope.targetBranch,
      baseSha: scope.baseSha,
      headSha: opts.headSha,
      model: opts.model,
      // "auto" deliberately stays stable when an identical HEAD changes from
      // a full review to an empty incremental diff on a pipeline retry.
      reasoning: opts.requestedReasoningEffort?.toLowerCase() ?? "auto",
      instructions: opts.instructions ?? [],
      focus: opts.focus ?? "",
      guidanceSnapshotSha: opts.guidanceSnapshotSha,
      humanNotes: (opts.humanNotes ?? [])
        .filter((note) => !note.system)
        .map((note) => JSON.stringify({ id: note.id, author: note.author?.id, body: note.body }))
        .sort(),
    }))
    .digest("hex");
}

export function buildReviewCacheMarker(
  key: string,
  review: ReviewOutput,
  workspacePath?: string | null,
  coverage?: ReviewCoverage,
): string {
  const portableReview: ReviewOutput = {
    ...review,
    findings: review.findings.map((finding) => ({
      ...withoutSourceSnippet(finding),
      code_location: {
        ...finding.code_location,
        absolute_file_path: `/workspace/${relativizeWorkspacePath(
          finding.code_location.absolute_file_path,
          workspacePath ?? undefined,
        )}`,
      },
    })),
  };
  const payload: ReviewCachePayload = { key, review: portableReview, coverage };
  const encoded = gzipSync(JSON.stringify(payload)).toString("base64url");
  return `<!-- hodor:cache:v1:${encoded} -->`;
}

/** Only authenticated notes are decoded. Untrusted markers never reach gunzip. */
export function findCachedReview(
  notes: readonly TrustedHodorNote[],
  key: string,
): (ReviewOutput & { coverage?: ReviewCoverage }) | null {
  const newestFirst = [...notes].sort((a, b) =>
    Date.parse(b.updated_at ?? b.created_at ?? "") -
    Date.parse(a.updated_at ?? a.created_at ?? ""),
  );

  for (const note of newestFirst) {
    const encoded = note.body?.match(CACHE_MARKER_RE)?.[1];
    if (!encoded || encoded.length > 500_000) continue;

    try {
      const payload = JSON.parse(
        gunzipSync(Buffer.from(encoded, "base64url"), { maxOutputLength: 1_000_000 }).toString("utf-8"),
      ) as Partial<ReviewCachePayload>;
      if (payload.key !== key || !payload.review) continue;
      const review = validateReviewOutput(payload.review);
      const coverage = Value.Check(COVERAGE_SCHEMA, payload.coverage) ? payload.coverage : undefined;
      return { ...review, findings: review.findings.map(withoutSourceSnippet), coverage };
    } catch {
      // Ignore malformed or obsolete markers and perform a fresh review.
    }
  }

  return null;
}

/**
 * `existing_code` is source text the model copied to anchor a finding. It is
 * consumed by location resolution before the marker is built, and the marker
 * is posted in a note, so it must not carry source the review flagged, such
 * as a committed credential. Markers written before this change still hold it.
 */
function withoutSourceSnippet(finding: ReviewFinding): ReviewFinding {
  const { existing_code: _existingCode, ...rest } = finding;
  return rest;
}

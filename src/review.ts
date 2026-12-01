import { isAbsolute } from "node:path";
import type { ConstrainedSamplingConfig } from "@earendil-works/pi-ai";
import { Type } from "typebox";
import type { ReviewOutput, ReviewPriority } from "./types.js";
import { isRecord } from "./utils/json.js";

const REVIEW_PRIORITY_TAGS = new Map<string, ReviewPriority>([
  ["[P0]", 0],
  ["[P1]", 1],
  ["[P2]", 2],
  ["[P3]", 3],
]);

// Strict tool use on Claude (Anthropic and Bedrock) does not support numeric or
// string-length bounds (minimum, maximum, minLength, maxLength) and may reject them
// with a 400. Priority is an enum, and validateReviewOutput() checks the rest.
export const REVIEW_LOCATION_SCHEMA = Type.Object(
  {
    absolute_file_path: Type.String(),
    line_range: Type.Object(
      {
        start: Type.Integer(),
        end: Type.Integer(),
      },
      { additionalProperties: false },
    ),
  },
  { additionalProperties: false },
);

export const REVIEW_FINDING_SCHEMA = Type.Object(
  {
    title: Type.String(),
    body: Type.String(),
    priority: Type.Union([Type.Literal(0), Type.Literal(1), Type.Literal(2), Type.Literal(3)]),
    code_location: REVIEW_LOCATION_SCHEMA,
    existing_code: Type.Optional(Type.String()),
    suggestion: Type.Optional(Type.String()),
  },
  { additionalProperties: false },
);

export const SUBMIT_REVIEW_SCHEMA = Type.Object(
  {
    findings: Type.Array(REVIEW_FINDING_SCHEMA),
    overall_correctness: Type.Union([
      Type.Literal("patch is correct"),
      Type.Literal("patch is incorrect"),
    ]),
    overall_explanation: Type.String(),
    resolved_findings: Type.Optional(Type.Array(Type.String())),
  },
  { additionalProperties: false },
);

export const SUBMIT_REVIEW_CONSTRAINED_SAMPLING: ConstrainedSamplingConfig = {
  type: "json_schema",
  strict: "prefer",
};

const NULLABLE_FINDING_FIELDS = ["existing_code", "suggestion"];

/**
 * Models often send `null` for optional fields, or one id where the schema
 * wants a list. Pi's validateToolArguments drops null fields and converts a
 * lone string to an array on the tool path; Pi does not export that helper,
 * so the text-fallback path applies the same normalization here.
 */
export function normalizeOptionalFields(value: unknown): unknown {
  if (!isRecord(value) || !Array.isArray(value.findings)) return value;
  const findings: unknown[] = value.findings.map((finding: unknown) => {
    if (!isRecord(finding)) return finding;
    return Object.fromEntries(
      Object.entries(finding).filter(
        ([key, fieldValue]) =>
          !(NULLABLE_FINDING_FIELDS.includes(key) && (fieldValue === null || fieldValue === "")),
      ),
    );
  });
  const { resolved_findings: resolvedFindings, ...rest } = value;
  if (resolvedFindings === null) return { ...rest, findings };
  if (typeof resolvedFindings === "string") return { ...rest, findings, resolved_findings: [resolvedFindings] };
  return { ...value, findings };
}

export function validateReviewOutput(review: ReviewOutput): ReviewOutput {
  if (review.overall_explanation.trim().length === 0) {
    throw new Error("submit_review overall_explanation must be non-empty");
  }
  if (review.resolved_findings?.some((id) => id.length === 0)) {
    throw new Error("submit_review resolved_findings entries must be non-empty");
  }

  // Auto-correct verdict when it contradicts findings. Findings are the ground truth;
  // the verdict field is mechanically derivable. Throwing here would prevent `terminate: true`
  // from being returned, leaving pi's error-handling behavior undefined.
  if (review.findings.length > 0 && review.overall_correctness !== "patch is incorrect") {
    review = { ...review, overall_correctness: "patch is incorrect" };
  } else if (review.findings.length === 0 && review.overall_correctness !== "patch is correct") {
    review = { ...review, overall_correctness: "patch is correct" };
  }

  for (const [index, finding] of review.findings.entries()) {
    const label = `submit_review finding ${index + 1}`;
    if (finding.title.trim().length === 0) {
      throw new Error(`${label} title must be non-empty`);
    }
    if (finding.body.trim().length === 0) {
      throw new Error(`${label} body must be non-empty`);
    }
    if (finding.existing_code === "") {
      throw new Error(`${label} existing_code must be non-empty when present`);
    }
    if (finding.suggestion === "") {
      throw new Error(`${label} suggestion must be non-empty when present`);
    }

    const taggedPriority = getPriorityFromTitle(finding.title);
    if (taggedPriority == null) {
      throw new Error(`${label} title must start with [P0], [P1], [P2], or [P3]`);
    }
    if (finding.priority !== taggedPriority) {
      throw new Error(
        `${label} priority ${finding.priority} does not match title tag ${taggedPriority}`,
      );
    }

    const { absolute_file_path: filePath, line_range: lineRange } = finding.code_location;
    if (!isAbsolute(filePath)) {
      throw new Error(`${label} code_location.absolute_file_path must be absolute`);
    }
    if (lineRange.start < 1) {
      throw new Error(`${label} code_location line_range start must be >= 1`);
    }
    if (lineRange.start > lineRange.end) {
      throw new Error(`${label} code_location line_range start must be <= end`);
    }
  }

  return review;
}

function getPriorityFromTitle(title: string): ReviewPriority | null {
  const match = title.match(/^\[(P[0-3])\]/);
  if (!match) return null;
  return REVIEW_PRIORITY_TAGS.get(`[${match[1]}]`) ?? null;
}

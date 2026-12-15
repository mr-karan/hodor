import { createHash } from "node:crypto";
import type { HodorDiscussion, ThreadReply } from "./gitlab.js";
import { HODOR_REVIEW_MARKER } from "./render.js";
import type { ReviewFinding, ReviewPriority, ReviewStateFinding } from "./types.js";
import { relativizeWorkspacePath } from "./utils/path.js";

const FINDING_MARKER_RE = /<!--\s*hodor:finding:([a-f0-9]{64})\s*-->/i;
const FIXED_MARKER_RE = /<!--\s*hodor:fixed:([a-f0-9]{64}):([a-f0-9]{40})\s*-->/i;
const COMMIT_SHA_RE = /^[a-f0-9]{40}$/;
const SHORT_ID_MIN_LENGTH = 8;
const SHORT_ID_STEP = 4;
export const MAX_PROMPT_FINDING_THREADS = 15;
const MAX_THREAD_REPLIES = 2;
const FINDING_TITLE_RE = /^\*\*(\[P([0-3])\]\s+.+)\*\*\s*$/m;
const NEAR_DUPLICATE_LINE_TOLERANCE = 3;
const TITLE_STOPWORDS = new Set([
  "the", "and", "for", "that", "this", "with", "from", "into", "when", "where",
  "not", "are", "was", "has", "can", "use", "add", "set", "get", "keep", "avoid",
  "only", "its", "all", "new", "old", "also", "instead", "without", "before", "after",
]);

function normalizeFindingTitle(title: string): string {
  return title.replace(/^\[P[0-3]\]\s*/, "").trim().toLowerCase();
}

function tokenizeFindingTitle(title: string): Set<string> {
  const tokens = normalizeFindingTitle(title)
    .split(/[^a-z0-9_]+/)
    .filter((token) => token.length >= 3 && !TITLE_STOPWORDS.has(token));
  return new Set(tokens);
}

/**
 * True when two findings on the same file sit within a few lines of each other
 * and at least half of all their distinctive title terms are shared (Jaccard
 * >= 0.5, minimum 2 shared). Measuring against the union, not the smaller set,
 * keeps two distinct checks on one subject ("reject tokens with expired
 * timestamps" vs "reject tokens with wrong audience") apart.
 */
export function isNearDuplicateFinding(
  candidate: { filePath?: string; lineRange?: { start: number; end: number }; title: string },
  existing: { filePath?: string; line?: number; title: string },
): boolean {
  if (!candidate.filePath || !existing.filePath || candidate.filePath !== existing.filePath) {
    return false;
  }
  if (!candidate.lineRange || existing.line == null) return false;
  // Only reworded titles get line tolerance. Repeated checks can sit on adjacent lines.
  if (normalizeFindingTitle(candidate.title) === normalizeFindingTitle(existing.title)) {
    return existing.line === candidate.lineRange.start;
  }
  if (
    existing.line < candidate.lineRange.start - NEAR_DUPLICATE_LINE_TOLERANCE ||
    existing.line > candidate.lineRange.end + NEAR_DUPLICATE_LINE_TOLERANCE
  ) {
    return false;
  }
  const a = tokenizeFindingTitle(candidate.title);
  const b = tokenizeFindingTitle(existing.title);
  let shared = 0;
  for (const token of a) {
    if (b.has(token)) shared++;
  }
  const union = a.size + b.size - shared;
  return shared >= 2 && shared / union >= 0.5;
}

function exactDiscussionMatcher(filePath: string, finding: ReviewFinding) {
  const line = finding.code_location.line_range.start;
  const fingerprint = fingerprintFor(filePath, finding.title, line);
  const legacy = fingerprintFor(filePath, finding.title);
  return (discussion: HodorDiscussion): boolean => {
    const marker = getDiscussionFingerprint(discussion.body);
    return marker === fingerprint ||
      (marker === legacy && discussion.filePath === filePath && discussion.line === line);
  };
}

/**
 * Find an unresolved Hodor discussion that already covers `finding`, either by
 * exact fingerprint or by near-duplicate file/line + title overlap.
 *
 * Near-duplicate matching skips threads already confirmed fixed, so a recurrence
 * gets a fresh thread, and threads less severe than the finding, so a reworded
 * match can never hide a more severe report or lower the blocking count.
 */
export function findMatchingOpenDiscussion(
  finding: ReviewFinding,
  discussions: readonly HodorDiscussion[],
  workspacePath?: string | null,
): HodorDiscussion | null {
  const filePath = relativizeWorkspacePath(
    finding.code_location.absolute_file_path,
    workspacePath ?? undefined,
  );
  const matches = exactDiscussionMatcher(filePath, finding);
  let exact: HodorDiscussion | null = null;
  let bestPriority = Infinity;
  for (const discussion of discussions) {
    if (discussion.resolved || !matches(discussion)) continue;
    const priority = Number(discussion.body.match(FINDING_TITLE_RE)?.[2] ?? Infinity);
    if (!exact || priority < bestPriority) {
      exact = discussion;
      bestPriority = priority;
    }
  }
  if (exact) return exact;
  for (const discussion of discussions) {
    if (discussion.resolved || discussion.fixedAtSha) continue;
    if (discussion.filePath !== filePath) continue;
    const parsed = parseDiscussionFinding(discussion);
    if (!parsed || finding.priority < parsed.priority) continue;
    if (
      isNearDuplicateFinding(
        { filePath, lineRange: finding.code_location.line_range, title: finding.title },
        { filePath: discussion.filePath, line: discussion.line, title: parsed.title },
      )
    ) {
      return discussion;
    }
  }
  return null;
}

/** A severity escalation needs a new inline note even when its identity matches. */
export function hasCoveringOpenDiscussion(
  finding: ReviewFinding,
  discussions: readonly HodorDiscussion[],
  workspacePath?: string | null,
): boolean {
  const matched = findMatchingOpenDiscussion(finding, discussions, workspacePath);
  if (!matched) return false;
  const existing = parseDiscussionFinding(matched);
  return !existing || existing.priority <= finding.priority;
}

/**
 * Fingerprints of the current findings plus the open threads they match, so a
 * reworded re-report keeps its earlier thread from being confirmed fixed.
 */
export function getCurrentFingerprints(
  findings: readonly ReviewFinding[],
  discussions: readonly HodorDiscussion[],
  workspacePath?: string | null,
): Set<string> {
  const fingerprints = new Set<string>();
  for (const finding of findings) {
    fingerprints.add(getFindingFingerprint(finding, workspacePath));
    const matched = findMatchingOpenDiscussion(finding, discussions, workspacePath);
    const matchedFp = matched ? getDiscussionFindingFingerprint(matched) : null;
    if (matchedFp) fingerprints.add(matchedFp);
  }
  for (const discussion of discussions) {
    if (discussion.resolved) continue;
    const key = getDiscussionFindingFingerprint(discussion);
    if (!key || !fingerprints.has(key)) continue;
    const marker = getDiscussionFingerprint(discussion.body);
    if (marker) fingerprints.add(marker);
  }
  return fingerprints;
}

function fingerprintFor(path: string, title: string, line?: number): string {
  const hash = createHash("sha256").update(`${path}\n${normalizeFindingTitle(title)}`);
  if (line !== undefined) hash.update(`\n${line}`);
  return hash.digest("hex");
}

export function getFindingFingerprint(
  finding: ReviewFinding,
  workspacePath?: string | null,
): string {
  const path = relativizeWorkspacePath(
    finding.code_location.absolute_file_path,
    workspacePath ?? undefined,
  );
  return fingerprintFor(path, finding.title, finding.code_location.line_range.start);
}

// Use the GitLab anchor to disambiguate old path/title markers. Fix ids and
// replies must still refer to the original marker stored on the thread.
export function getDiscussionFindingFingerprint(discussion: HodorDiscussion): string | null {
  const marker = getDiscussionFingerprint(discussion.body);
  const { filePath, line } = discussion;
  if (!marker || !filePath || line == null) return marker;
  const title = discussion.body.match(FINDING_TITLE_RE)?.[1];
  if (!title || marker !== fingerprintFor(filePath, title)) return marker;
  return fingerprintFor(filePath, title, line);
}

function keepMostSevere<T extends { priority: ReviewPriority }>(
  findings: Map<string, T>,
  key: string,
  finding: T,
): void {
  const previous = findings.get(key);
  if (!previous || finding.priority < previous.priority) findings.set(key, finding);
}

export function deduplicateFindings(
  findings: readonly ReviewFinding[],
  workspacePath?: string | null,
): ReviewFinding[] {
  const unique = new Map<string, ReviewFinding>();
  for (const finding of findings) {
    keepMostSevere(unique, getFindingFingerprint(finding, workspacePath), finding);
  }
  return [...unique.values()];
}

export function getDiscussionFingerprint(body: string): string | null {
  return body.match(FINDING_MARKER_RE)?.[1]?.toLowerCase() ?? null;
}

export interface FixedMarker {
  fingerprint: string;
  sha: string;
}

export function getFixedMarker(body: string): FixedMarker | null {
  const match = body.match(FIXED_MARKER_RE);
  if (!match) return null;
  return { fingerprint: match[1].toLowerCase(), sha: match[2].toLowerCase() };
}

export function isCommitSha(value: string): boolean {
  return COMMIT_SHA_RE.test(value);
}

/** The reply Hodor posts on a finding thread that a review confirmed fixed. */
export function buildFixedReplyBody(fingerprint: string, headSha: string): string {
  return (
    `${HODOR_REVIEW_MARKER}\n<!-- hodor:fixed:${fingerprint}:${headSha} -->\n` +
    `Fixed in \`${headSha.slice(0, 8)}\`. Resolve this thread if you agree.`
  );
}

/** An open Hodor finding thread the model may confirm fixed, by `id`. */
export interface FixCandidate {
  id: string;
  fingerprint: string;
  discussionId: string;
  /** Title with its priority tag, for example "[P2] Keep the schema in sync". */
  title: string;
  filePath?: string;
}

/**
 * Shortest fingerprint prefix (8, 12, 16, ... hex) that no other open thread
 * fingerprint shares. Deterministic for a given set of open threads.
 */
function getShortId(fingerprint: string, openFingerprints: ReadonlySet<string>): string {
  for (let length = SHORT_ID_MIN_LENGTH; length < fingerprint.length; length += SHORT_ID_STEP) {
    const prefix = fingerprint.slice(0, length);
    const shared = [...openFingerprints].some(
      (other) => other !== fingerprint && other.startsWith(prefix),
    );
    if (!shared) return prefix;
  }
  return fingerprint;
}

/**
 * Open Hodor threads without a fixed-reply, each with a short id. Threads
 * that share a full fingerprint with another open thread get no id: an id
 * must name exactly one thread. Ids are unique prefixes across all open
 * threads, so resolveFixedThreads maps them back without ambiguity.
 */
export function buildFixCandidates(discussions: readonly HodorDiscussion[]): FixCandidate[] {
  const threadsByFingerprint = new Map<string, HodorDiscussion[]>();
  for (const discussion of discussions) {
    if (discussion.resolved) continue;
    const fingerprint = getDiscussionFingerprint(discussion.body);
    if (!fingerprint) continue;
    const threads = threadsByFingerprint.get(fingerprint) ?? [];
    threads.push(discussion);
    threadsByFingerprint.set(fingerprint, threads);
  }

  const openFingerprints = new Set(threadsByFingerprint.keys());
  const candidates: FixCandidate[] = [];
  for (const [fingerprint, threads] of threadsByFingerprint) {
    if (threads.length !== 1) continue;
    const [thread] = threads;
    if (thread.fixedAtSha) continue;
    const finding = parseDiscussionFinding(thread);
    if (!finding) continue;
    candidates.push({
      id: getShortId(fingerprint, openFingerprints),
      fingerprint,
      discussionId: thread.discussionId,
      title: finding.title,
      filePath: thread.filePath,
    });
  }
  return candidates;
}

export type FindingThreadStatus = "open" | "fixed" | "resolved";

/** One Hodor finding thread as the review prompt shows it. */
export interface FindingThread {
  /** Set only when the model may list this thread in resolved_findings. */
  fixId?: string;
  title: string;
  filePath?: string;
  line?: number;
  body?: string;
  status: FindingThreadStatus;
  resolvedBy?: string;
  /** Up to the two most recent non-trivial human replies, oldest first. */
  replies: ThreadReply[];
}

/** A reply with no letters or digits (emoji, punctuation), or a bare +1/-1. */
function isTrivialReply(body: string): boolean {
  const text = body.trim();
  return /^[+-]1$/.test(text) || !/[\p{L}\p{N}]/u.test(text);
}

function threadRank(thread: FindingThread): number {
  if (thread.status === "open") return thread.fixId ? 0 : 1;
  return thread.status === "fixed" ? 2 : 3;
}

/**
 * Hodor finding threads for the review prompt, open and resolved, with their
 * latest human replies. Open threads come first; resolved threads follow,
 * newest first. Open candidates with a file location may be checked against
 * current code, including files outside the incremental diff.
 */
export function selectFindingThreads(
  discussions: readonly HodorDiscussion[],
  candidates: readonly FixCandidate[],
  limit = MAX_PROMPT_FINDING_THREADS,
): FindingThread[] {
  const candidatesByDiscussion = new Map(candidates.map((candidate) => [candidate.discussionId, candidate]));
  const threads: Array<{ thread: FindingThread; updatedAt: number }> = [];
  for (const discussion of discussions) {
    const finding = parseDiscussionFinding(discussion);
    if (!finding) continue;
    const candidate = candidatesByDiscussion.get(discussion.discussionId);
    const status: FindingThreadStatus = discussion.resolved
      ? "resolved"
      : discussion.fixedAtSha ? "fixed" : "open";
    const fixId =
      candidate?.filePath ? candidate.id : undefined;
    threads.push({
      thread: {
        ...(fixId ? { fixId } : {}),
        title: finding.title,
        filePath: discussion.filePath,
        ...(status === "open" ? { body: finding.body, line: discussion.line } : {}),
        status,
        ...(status === "resolved" && discussion.resolvedBy ? { resolvedBy: discussion.resolvedBy } : {}),
        replies: discussion.humanReplies
          .filter((reply) => !isTrivialReply(reply.body))
          .slice(-MAX_THREAD_REPLIES),
      },
      updatedAt: Date.parse(discussion.updatedAt ?? "") || 0,
    });
  }
  return threads
    .sort((a, b) => threadRank(a.thread) - threadRank(b.thread) || b.updatedAt - a.updatedAt)
    .slice(0, limit)
    .map(({ thread }) => thread);
}

export type FixRejectionReason =
  | "unknown id"
  | "duplicate id"
  | "thread file not inspected"
  | "re-reported in this review";

/**
 * Keep only ids that name a candidate shown in this run, whose code was
 * supplied in the diff or read by the model, and was not reported again.
 * Accepted ids are canonical full fingerprints.
 */
export function selectVerifiedFixes(
  ids: readonly string[],
  candidates: readonly FixCandidate[],
  context: {
    changedFiles: readonly string[];
    inspectedFiles?: ReadonlySet<string>;
    currentFingerprints: ReadonlySet<string>;
  },
): { accepted: string[]; rejected: Array<{ id: string; reason: FixRejectionReason }> } {
  const candidatesById = new Map<string, FixCandidate>();
  for (const candidate of candidates) {
    candidatesById.set(candidate.id, candidate);
    candidatesById.set(candidate.fingerprint, candidate);
  }
  const changedFiles = new Set(context.changedFiles);
  const accepted: string[] = [];
  const rejected: Array<{ id: string; reason: FixRejectionReason }> = [];
  for (const id of ids) {
    const normalizedId = id
      .trim()
      .replace(/^\[?(?:fix_)?id:([^\]\s]+)\]?$/i, "$1")
      .toLowerCase();
    const candidate = candidatesById.get(normalizedId);
    if (!candidate) {
      rejected.push({ id, reason: "unknown id" });
    } else if (accepted.includes(candidate.fingerprint)) {
      rejected.push({ id, reason: "duplicate id" });
    } else if (!candidate.filePath || (!changedFiles.has(candidate.filePath) && !context.inspectedFiles?.has(candidate.filePath))) {
      rejected.push({ id, reason: "thread file not inspected" });
    } else if (context.currentFingerprints.has(candidate.fingerprint)) {
      rejected.push({ id, reason: "re-reported in this review" });
    } else {
      accepted.push(candidate.fingerprint);
    }
  }
  return { accepted, rejected };
}

/**
 * Map verified full fingerprints to the open thread each one names. An id that
 * matches no open thread, or more than one, is skipped.
 */
export function resolveFixedThreads(
  ids: readonly string[],
  discussions: readonly HodorDiscussion[],
): Map<string, HodorDiscussion> {
  const resolved = new Map<string, HodorDiscussion>();
  for (const id of ids) {
    const matches = discussions.filter((discussion) =>
      !discussion.resolved &&
      getDiscussionFingerprint(discussion.body) === id,
    );
    if (matches.length !== 1) continue;
    const [thread] = matches;
    const fingerprint = getDiscussionFingerprint(thread.body);
    if (fingerprint) resolved.set(fingerprint, thread);
  }
  return resolved;
}

function parseDiscussionFinding(
  discussion: HodorDiscussion,
  fingerprint = getDiscussionFindingFingerprint(discussion),
): ReviewStateFinding | null {
  const titleMatch = discussion.body.match(FINDING_TITLE_RE);
  if (!fingerprint || !titleMatch) return null;

  const titleLineEnd = discussion.body.indexOf("\n", titleMatch.index ?? 0);
  const remainder = titleLineEnd >= 0 ? discussion.body.slice(titleLineEnd + 1).trim() : "";
  const suggestionStart = remainder.indexOf("\n\n```suggestion");
  const body = (suggestionStart >= 0 ? remainder.slice(0, suggestionStart) : remainder).trim();
  const priority = Number(titleMatch[2]) as ReviewPriority;

  return {
    fingerprint,
    title: titleMatch[1],
    body,
    priority,
    filePath: discussion.filePath,
    lineRange:
      discussion.line == null
        ? undefined
        : { start: discussion.line, end: discussion.line },
  };
}

export interface ReviewState {
  /** Findings that still count as open: current ones plus open threads not confirmed fixed. */
  open: ReviewStateFinding[];
  /** Open threads confirmed fixed and waiting for a human to resolve them. */
  fixedAwaiting: number;
}

/**
 * An open thread is fixed and waiting to be resolved when it has a trusted
 * fixed-reply or this review verified it fixed, unless this review reported
 * the same finding again. A re-reported finding is open, even after an older
 * fixed-reply.
 */
export function mergeReviewStateFindings(
  currentFindings: ReviewFinding[],
  discussions: HodorDiscussion[],
  workspacePath?: string | null,
  options: {
    suppressResolvedCurrent?: boolean;
    /** Verified ids from this review's resolved_findings. */
    resolvedFindingIds?: readonly string[];
  } = {},
): ReviewState {
  const { suppressResolvedCurrent = false, resolvedFindingIds = [] } = options;
  const merged = new Map<string, ReviewStateFinding>();
  const matchedOpenThreads = new Set<HodorDiscussion>();
  const currentFingerprints = new Set<string>();
  for (const finding of currentFindings) {
    const filePath = relativizeWorkspacePath(finding.code_location.absolute_file_path, workspacePath ?? undefined);
    if (suppressResolvedCurrent) {
      const matches = exactDiscussionMatcher(filePath, finding);
      if (
        discussions.some((thread) => thread.resolved && matches(thread)) &&
        !discussions.some((thread) => !thread.resolved && matches(thread))
      ) continue;
    }
    const fingerprint = getFindingFingerprint(finding, workspacePath);
    currentFingerprints.add(fingerprint);
    const matchedOpen = findMatchingOpenDiscussion(finding, discussions, workspacePath);
    const matchedFp = matchedOpen ? getDiscussionFindingFingerprint(matchedOpen) : null;
    if (matchedOpen && matchedFp) {
      matchedOpenThreads.add(matchedOpen);
      currentFingerprints.add(matchedFp);
      // A reworded re-report must not lower the severity the open thread shows.
      const existing = parseDiscussionFinding(matchedOpen, matchedFp);
      if (existing && existing.priority < finding.priority) {
        keepMostSevere(merged, matchedFp, existing);
        continue;
      }
    }
    keepMostSevere(merged, fingerprint, {
      fingerprint,
      title: finding.title,
      body: finding.body,
      priority: finding.priority,
      filePath,
      lineRange: finding.code_location.line_range,
    });
  }

  const verifiedFixed = new Set(resolveFixedThreads(resolvedFindingIds, discussions).values());
  let fixedAwaiting = 0;

  for (const discussion of discussions) {
    if (discussion.resolved || matchedOpenThreads.has(discussion)) continue;
    const key = getDiscussionFindingFingerprint(discussion);
    if (!key) continue;
    if ((discussion.fixedAtSha || verifiedFixed.has(discussion)) && !currentFingerprints.has(key)) {
      fixedAwaiting++;
      continue;
    }
    const finding = parseDiscussionFinding(discussion, key);
    if (finding) keepMostSevere(merged, key, finding);
  }

  return { open: [...merged.values()], fixedAwaiting };
}

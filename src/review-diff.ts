import type { Platform, TrustedHodorNote } from "./types.js";
import { exec } from "./utils/exec.js";
import { logger } from "./utils/logger.js";

const HODOR_REVIEW_SHA_RE = /^\s*<!--\s*hodor:sha:([a-f0-9]{40})\s*-->/i;

export type ReviewDiffMode = "full" | "incremental" | "snapshot" | "local" | "reused";

export interface PreviousReviewBase {
  sha: string;
  mode: "incremental" | "snapshot";
  /**
   * Commit or virtual merge-tree SHA to diff against HEAD when a rewritten
   * branch's delta can be isolated without target-branch commits (same base
   * amend/squash, or a clean in-memory 3-way rebase via `git merge-tree`).
   * Undefined on GitLab when history cannot be cleanly isolated, in which case
   * Hodor falls back to reviewing the full MR diff against the current base.
   */
  diffFrom?: string;
}

export interface ReviewDiffArgsOptions {
  platform: Platform;
  targetBranch: string;
  diffBaseSha?: string | null;
  previousReviewSha?: string | null;
  reviewDiffMode?: ReviewDiffMode;
  /** Clean diff base for a rewritten branch (same-base amend or merge-tree SHA). */
  snapshotDiffFrom?: string | null;
  localMode?: boolean;
}

export interface DiffStats {
  files: number;
  additions: number;
  deletions: number;
  bytes: number;
}

/**
 * Build the git diff arguments used by both the embedded diff and the prompt.
 *
 * A rewritten GitLab MR branch falls back to the current MR base unless a clean
 * delta base (`snapshotDiffFrom`) was computed without target-branch commits.
 */
export function getReviewDiffArgs(options: ReviewDiffArgsOptions): string[] {
  const {
    platform,
    targetBranch,
    diffBaseSha,
    previousReviewSha,
    reviewDiffMode,
    snapshotDiffFrom,
    localMode = false,
  } = options;
  const rebasedGitlabReview =
    platform === "gitlab" && reviewDiffMode === "snapshot" && !snapshotDiffFrom;

  if (previousReviewSha && !rebasedGitlabReview) {
    return reviewDiffMode === "snapshot"
      ? ["--no-pager", "diff", snapshotDiffFrom ?? previousReviewSha, "HEAD"]
      : ["--no-pager", "diff", `${previousReviewSha}...HEAD`];
  }
  if (localMode) return ["--no-pager", "diff", targetBranch];
  if (diffBaseSha) return ["--no-pager", "diff", diffBaseSha, "HEAD"];
  return ["--no-pager", "diff", `origin/${targetBranch}...HEAD`];
}

/** Only authenticated notes may move the incremental base. */
export function getHodorReviewShaCandidates(
  notes: readonly TrustedHodorNote[],
): string[] {
  if (notes.length === 0) return [];

  const candidates: Array<{ sha: string; reviewedAtMs: number | null; index: number }> = [];
  for (const [index, note] of notes.entries()) {
    const match = note.body?.match(HODOR_REVIEW_SHA_RE);
    if (!match) continue;
    const reviewedAtMs = Date.parse(note.updated_at ?? note.created_at ?? "");
    candidates.push({
      sha: match[1],
      reviewedAtMs: Number.isFinite(reviewedAtMs) ? reviewedAtMs : null,
      index,
    });
  }

  candidates.sort((a, b) => {
    if (a.reviewedAtMs != null && b.reviewedAtMs != null && a.reviewedAtMs !== b.reviewedAtMs) {
      return b.reviewedAtMs - a.reviewedAtMs;
    }
    if (a.reviewedAtMs != null && b.reviewedAtMs == null) return -1;
    if (a.reviewedAtMs == null && b.reviewedAtMs != null) return 1;
    return a.index - b.index;
  });

  return [...new Set(candidates.map(({ sha }) => sha))];
}

const HEX_SHA_RE = /^[a-f0-9]{40}(?:[a-f0-9]{24})?$/;

/**
 * Isolate a rewritten branch's pure delta since `previousSha` without including
 * target-branch commits:
 * 1. If `previousSha` and `HEAD` share the same merge-base with the target
 *    branch (amend/squash force-push without rebase), diff directly from
 *    `previousSha`.
 * 2. If the branch was rebased onto a newer target commit (`currentBaseSha`),
 *    compute an in-memory 3-way merge of `previousSha` onto `currentBaseSha`
 *    via `git merge-tree --write-tree --merge-base`. When clean, diffing that
 *    virtual tree against `HEAD` cancels out all target-branch commits and all
 *    unchanged rebased hunks.
 * Returns undefined on merge conflicts or missing history so callers fall back
 * to the full MR diff.
 */
export async function resolveRewrittenSnapshotDiffFrom(opts: {
  workspacePath: string;
  previousSha: string;
  currentBaseSha: string;
  targetBranchSha: string;
}): Promise<string | undefined> {
  const { workspacePath, previousSha, currentBaseSha, targetBranchSha } = opts;
  let oldBase: string;
  try {
    const { stdout } = await exec("git", ["merge-base", previousSha, targetBranchSha], {
      cwd: workspacePath,
    });
    oldBase = stdout.trim();
  } catch {
    return undefined;
  }
  if (!HEX_SHA_RE.test(oldBase)) return undefined;

  if (oldBase === currentBaseSha) {
    logger.info(
      `Rewritten branch shares merge base ${currentBaseSha.slice(0, 8)}; diffing directly from ${previousSha.slice(0, 8)}`,
    );
    return previousSha;
  }

  try {
    const { stdout } = await exec(
      "git",
      ["merge-tree", "--write-tree", "--merge-base", oldBase, previousSha, currentBaseSha],
      { cwd: workspacePath },
    );
    const treeSha = stdout.split(/\r?\n/, 1)[0]?.trim() ?? "";
    if (!HEX_SHA_RE.test(treeSha)) return undefined;
    logger.info(
      `Computed clean rebased snapshot tree ${treeSha.slice(0, 8)} (${oldBase.slice(0, 8)} -> ${currentBaseSha.slice(0, 8)}); reviewing delta only`,
    );
    return treeSha;
  } catch {
    logger.info(
      `Rebased branch (${oldBase.slice(0, 8)} -> ${currentBaseSha.slice(0, 8)}) has merge conflicts or unsupported merge-tree; falling back to full MR diff`,
    );
    return undefined;
  }
}

export async function findLatestReviewBase(
  notes: readonly TrustedHodorNote[],
  workspacePath: string,
  options?: {
    currentBaseSha?: string | null;
    targetBranchSha?: string | null;
  },
): Promise<PreviousReviewBase | null> {
  const candidates = getHodorReviewShaCandidates(notes);
  if (candidates.length === 0) return null;

  logger.info(`Found ${candidates.length} previous Hodor review marker(s)`);
  for (const sha of candidates) {
    try {
      let objectType: string;
      try {
        ({ stdout: objectType } = await exec("git", ["cat-file", "-t", sha], {
          cwd: workspacePath,
        }));
      } catch {
        // Rewritten commits may no longer be reachable from the checked-out
        // branch, especially in shallow CI clones. Most Git servers still let
        // an authenticated client fetch the exact object by SHA.
        await exec("git", ["fetch", "--quiet", "origin", sha], {
          cwd: workspacePath,
        });
        ({ stdout: objectType } = await exec("git", ["cat-file", "-t", sha], {
          cwd: workspacePath,
        }));
      }
      if (objectType.trim() !== "commit") throw new Error("not a commit");

      try {
        await exec("git", ["merge-base", "--is-ancestor", sha, "HEAD"], {
          cwd: workspacePath,
        });
        return { sha, mode: "incremental" };
      } catch {
        const diffFrom =
          options?.currentBaseSha && options?.targetBranchSha
            ? await resolveRewrittenSnapshotDiffFrom({
                workspacePath,
                previousSha: sha,
                currentBaseSha: options.currentBaseSha,
                targetBranchSha: options.targetBranchSha,
              })
            : undefined;
        logger.info(
          `Previous review SHA ${sha.slice(0, 8)} is not an ancestor; using snapshot delta`,
        );
        return diffFrom ? { sha, mode: "snapshot", diffFrom } : { sha, mode: "snapshot" };
      }
    } catch {
      logger.info(
        `Skipping previous review SHA ${sha.slice(0, 8)}; commit is unavailable`,
      );
    }
  }
  return null;
}

/**
 * The commit the target side of the review diff is computed against: the
 * known MR diff base, or the merge base with origin/<target>. Returns null
 * when neither is available.
 */
export async function resolveReviewBaseSha(
  workspacePath: string,
  targetBranch: string,
  diffBaseSha: string | null,
): Promise<string | null> {
  if (diffBaseSha) return diffBaseSha;
  try {
    const { stdout } = await exec("git", ["merge-base", "HEAD", `origin/${targetBranch}`], {
      cwd: workspacePath,
    });
    return stdout.trim() || null;
  } catch {
    return null;
  }
}

export function getDiffStats(diff: string): DiffStats {
  let files = 0;
  let additions = 0;
  let deletions = 0;

  for (const line of diff.split("\n")) {
    if (line.startsWith("diff --git ")) files++;
    else if (line.startsWith("+") && !line.startsWith("+++")) additions++;
    else if (line.startsWith("-") && !line.startsWith("---")) deletions++;
  }

  return {
    files,
    additions,
    deletions,
    bytes: Buffer.byteLength(diff, "utf-8"),
  };
}

const GIT_ESCAPES: Record<string, string> = {
  a: "\x07", b: "\b", t: "\t", n: "\n", v: "\v", f: "\f", r: "\r", '"': '"', "\\": "\\",
};

export function decodeGitPath(path: string): string {
  if (!path.startsWith('"') || !path.endsWith('"')) return path;
  // Consecutive octal escapes encode bytes of the same UTF-8 sequence.
  return path.slice(1, -1).replace(/(?:\\[0-3][0-7]{2})+|\\[abtnvfr"\\]/g, (escape) => {
    if (escape.length === 2) return GIT_ESCAPES[escape[1]];
    return Buffer.from(escape.slice(1).split("\\").map((octal) => parseInt(octal, 8))).toString("utf8");
  });
}

export function parseDiffHeader(section: string): { oldPath: string; newPath: string } | null {
  const match = /^diff --git ("a\/(?:[^"\\\n]|\\.)+"|a\/.+?) ("b\/(?:[^"\\\n]|\\.)+"|b\/.+)(?:\n|$)/.exec(section);
  if (!match) return null;
  return { oldPath: decodeGitPath(match[1]).slice(2), newPath: decodeGitPath(match[2]).slice(2) };
}

export function getChangedFiles(diff: string): string[] {
  const files = new Set<string>();
  for (const [line] of diff.matchAll(/^diff --git .*$/gm)) {
    const header = parseDiffHeader(line);
    if (header) files.add(header.newPath);
  }
  return [...files];
}

/** Parse git diff --name-status -z, preserving both sides of renames and copies. */
export function getChangedPaths(output: string): string[] {
  const fields = output.split("\0");
  const paths = new Set<string>();
  for (let index = 0; index < fields.length && fields[index];) {
    const status = fields[index++];
    const count = /^[RC]/.test(status) ? 2 : 1;
    for (let part = 0; part < count; part++) {
      const path = fields[index++];
      if (!path) throw new Error("Invalid changed-path output from git diff");
      paths.add(path);
    }
  }
  return [...paths];
}

const GUIDANCE_FILE_PATTERN = /(?:^|\/)(?:AGENTS|CLAUDE)\.md$/;

const DIFF_SKIP_PATTERNS: RegExp[] = [
  /(?:^|\/)testdata\//,
  /(?:^|\/)vendor\//,
  /(?:^|\/)(?:package-lock\.json|yarn\.lock|pnpm-lock\.yaml|bun\.lock|go\.sum|Cargo\.lock|poetry\.lock|uv\.lock|Pipfile\.lock|Gemfile\.lock|composer\.lock|flake\.lock)$/,
  /(?:\.pb\.go|_pb2\.py|\.generated\.[^/]+|\.gen\.(?:ts|tsx|js|go)|\.snap|\.min\.(?:js|css)|\.js\.map|\.css\.map)$/,
  /\.mdx?$/,
];

const HUNK_HEADER_RE = /^@@ -\d+(?:,(\d+))? \+(\d+)(?:,(\d+))? @@/;

/**
 * Prefix each new-side (added or context) hunk line in a unified diff with its
 * 1-indexed new-file line number (`L42|+...` or `L42| ...`), leaving deleted
 * lines unnumbered (`   |-...`) and file/hunk headers untouched.
 *
 * Eliminates LLM line-counting errors and lets the model pass exact offsets to
 * `read` without extra `grep` turns.
 */
export function annotateDiffWithLineNumbers(diff: string): string {
  if (!diff) return diff;
  const lines = diff.split("\n");
  const out: string[] = [];
  // Remaining old/new line counts of the current hunk. Inside a hunk every
  // line is content, even one that looks like a `--- `/`+++ ` file header
  // (a deleted `-- comment` or an added `++i`).
  let oldRemaining = 0;
  let newRemaining = 0;
  let newLine = 0;

  for (const line of lines) {
    const inHunk = oldRemaining > 0 || newRemaining > 0;
    if (!inHunk || line.startsWith("diff --git ") || line.startsWith("@@ ")) {
      oldRemaining = 0;
      newRemaining = 0;
      const hunkMatch = HUNK_HEADER_RE.exec(line);
      if (hunkMatch) {
        oldRemaining = hunkMatch[1] === undefined ? 1 : Number(hunkMatch[1]);
        newLine = Number(hunkMatch[2]);
        newRemaining = hunkMatch[3] === undefined ? 1 : Number(hunkMatch[3]);
      }
      out.push(line);
      continue;
    }
    if (line.startsWith("+")) {
      out.push(`L${newLine}|${line}`);
      newLine++;
      newRemaining--;
    } else if (line.startsWith(" ")) {
      out.push(`L${newLine}|${line}`);
      newLine++;
      newRemaining--;
      oldRemaining--;
    } else if (line.startsWith("-")) {
      out.push(`   |${line}`);
      oldRemaining--;
    } else {
      // "\ No newline at end of file" and anything unexpected pass through.
      out.push(line);
    }
  }
  return out.join("\n");
}

export function filterEmbeddedDiff(
  rawDiff: string,
): { filtered: string; skippedFiles: string[] } {
  const skippedFiles: string[] = [];
  const sections = rawDiff.split(/(?=^diff --git )/m);
  const kept: string[] = [];
  for (const section of sections) {
    const header = parseDiffHeader(section);
    if (!header) {
      kept.push(section);
      continue;
    }
    const filePath = header.oldPath;
    const isGuidanceChange = GUIDANCE_FILE_PATTERN.test(filePath) || GUIDANCE_FILE_PATTERN.test(header.newPath);
    if (!isGuidanceChange && DIFF_SKIP_PATTERNS.some((pattern) => pattern.test(filePath))) {
      skippedFiles.push(filePath);
    } else {
      kept.push(section);
    }
  }
  return { filtered: kept.join(""), skippedFiles };
}

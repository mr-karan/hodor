#!/usr/bin/env tsx
/**
 * Harvest real GitLab MR review threads into local RepoEvalCase JSON fixtures.
 *
 * For a given MR, inspects Hodor finding discussions grouped by the exact
 * (base_sha, head_sha) diff version they were anchored on:
 * - Threads confirmed fixed (`<!-- hodor:fixed:... -->`) -> expectedFindings
 * - Threads resolved by humans without a fix confirmation are listed as trap
 *   candidates for manual curation; `--auto-traps` writes them as trapFindings.
 *   A resolved thread is often a real bug the author fixed by hand, so it is
 *   not a trap without a human check.
 *
 * Only notes written by `--bot-user` count: anyone can quote a Hodor marker.
 *
 * Clones/updates a local bare mirror under `--repos-dir` so `scripts/run-evals.ts`
 * can replay the exact commit pair offline.
 */

import { execFileSync } from "node:child_process";
import { existsSync, mkdirSync, writeFileSync } from "node:fs";
import { join, relative, resolve } from "node:path";
import { parseEvalCase, type ExpectedFinding, type TrapFinding } from "../src/evaluation.js";
import { getDiscussionFingerprint, getFixedMarker } from "../src/review-state.js";
import type { ReviewPriority } from "../src/types.js";
import { parsePaginatedJsonArrays } from "../src/utils/json.js";

const args = process.argv.slice(2);

function flagValue(name: string): string | undefined {
  for (let i = args.length - 1; i >= 0; i--) {
    if (args[i] === name && args[i + 1] && !args[i + 1].startsWith("--")) return args[i + 1];
  }
  return undefined;
}

function flagValues(name: string): string[] {
  const out: string[] = [];
  for (let i = 0; i < args.length; i++) {
    if (args[i] === name && args[i + 1] && !args[i + 1].startsWith("--")) out.push(args[i + 1]);
  }
  return out;
}

const host = flagValue("--host") ?? process.env.GITLAB_HOST ?? "gitlab.com";
const project = flagValue("--project");
const mrs = flagValues("--mr");
const outDir = resolve(flagValue("--out") ?? "evals-harvested");
const reposDir = resolve(flagValue("--repos-dir") ?? join(outDir, "repos"));
const maxExpectedPriority = Number(flagValue("--max-expected-priority") ?? "2");
const botUser = flagValue("--bot-user");
const autoTraps = args.includes("--auto-traps");

if (!project || mrs.length === 0 || !botUser) {
  console.error(
    "Usage: tsx scripts/harvest-gitlab-evals.ts --host <host> --project <owner/repo> --bot-user <username> --mr <iid> [--mr <iid>...] --out <dir> [--repos-dir <dir>] [--max-expected-priority 0|1|2|3] [--auto-traps]",
  );
  process.exit(1);
}

function glabPaginated(endpoint: string): unknown[] {
  const raw = execFileSync("glab", ["api", "--paginate", "--hostname", host, endpoint], {
    encoding: "utf-8",
    maxBuffer: 256 * 1024 * 1024,
  });
  return parsePaginatedJsonArrays(raw);
}

function glabJson<T>(endpoint: string): T {
  const raw = execFileSync("glab", ["api", "--hostname", host, endpoint], {
    encoding: "utf-8",
    maxBuffer: 32 * 1024 * 1024,
  });
  return JSON.parse(raw) as T;
}

function ensureBareRepo(projectPath: string): string {
  mkdirSync(reposDir, { recursive: true });
  const slug = projectPath.replace(/\//g, "__");
  const bareDir = join(reposDir, `${slug}.git`);
  const url = `git@${host}:${projectPath}.git`;
  if (!existsSync(bareDir)) {
    console.error(`Cloning bare mirror ${projectPath} -> ${bareDir}`);
    execFileSync("git", ["clone", "--quiet", "--bare", url, bareDir], { stdio: "inherit" });
  } else {
    execFileSync("git", ["fetch", "--quiet", "origin"], { cwd: bareDir, stdio: "inherit" });
  }
  return bareDir;
}

function ensureCommit(bareDir: string, sha: string): boolean {
  try {
    execFileSync("git", ["cat-file", "-e", `${sha}^{commit}`], { cwd: bareDir, stdio: "ignore" });
    return true;
  } catch {
    try {
      execFileSync("git", ["fetch", "--quiet", "origin", sha], { cwd: bareDir, stdio: "ignore" });
      execFileSync("git", ["cat-file", "-e", `${sha}^{commit}`], { cwd: bareDir, stdio: "ignore" });
      return true;
    } catch {
      return false;
    }
  }
}

const STOPWORDS = new Set([
  "the", "and", "for", "that", "this", "with", "from", "into", "when", "where", "which",
  "should", "must", "need", "needs", "avoid", "keep", "use", "using", "make", "only",
  "before", "after", "instead", "without", "because", "still", "will", "would", "could",
  "been", "have", "does", "dont", "cant", "also", "more", "than", "then", "them", "they",
  "their", "there", "here", "each", "every", "both", "some", "same", "other", "such",
  "new", "old", "file", "code", "line", "lines", "change", "changes", "value", "values",
]);

function extractKeywordGroups(title: string): string[][] {
  const clean = title
    .replace(/^\[P[0-3]\]\s*/, "")
    .replace(/[`'"()[\]{},.:;!?]/g, " ")
    .toLowerCase();
  const tokens = clean
    .split(/\s+/)
    .filter((token) => token.length >= 4 && !STOPWORDS.has(token));
  const unique = [...new Set(tokens)];
  // Pick up to 2 most distinctive (longest) tokens as flexible keyword groups
  const sorted = [...unique].sort((a, b) => b.length - a.length);
  const picked = sorted.slice(0, 2);
  if (picked.length === 0) return [[clean.trim().split(/\s+/)[0] ?? "bug"]];
  return [picked];
}

interface RawDiscussion {
  id: string;
  notes?: Array<{
    id?: number;
    body?: string;
    system?: boolean;
    resolved?: boolean;
    author?: { username?: string };
    position?: {
      base_sha?: string;
      head_sha?: string;
      new_path?: string;
      old_path?: string;
      new_line?: number | null;
      old_line?: number | null;
    };
  }>;
}

const TITLE_RE = /\*\*(\[P([0-3])\]\s+[^\n*]+)\*\*/;

mkdirSync(outDir, { recursive: true });
const bareRepo = ensureBareRepo(project);
const encoded = encodeURIComponent(project);

let written = 0;

for (const mr of mrs) {
  const mrInfo = glabJson<{ title?: string; state?: string }>(`projects/${encoded}/merge_requests/${mr}`);
  const discussions = glabPaginated(`projects/${encoded}/merge_requests/${mr}/discussions?per_page=100`) as RawDiscussion[];

  const byCommitPair = new Map<string, {
    base: string;
    head: string;
    expected: ExpectedFinding[];
    traps: TrapFinding[];
    notes: string[];
  }>();

  for (const disc of discussions) {
    const notes = disc.notes ?? [];
    const first = notes[0];
    if (!first || first.system || typeof first.body !== "string") continue;
    if (first.author?.username !== botUser) continue;
    const fingerprint = getDiscussionFingerprint(first.body);
    if (!fingerprint) continue;

    const titleMatch = first.body.match(TITLE_RE);
    const pos = first.position;
    if (!titleMatch || !pos?.base_sha || !pos?.head_sha) continue;

    const filePath = pos.new_path || pos.old_path;
    const line = pos.new_line ?? pos.old_line;
    if (!filePath || typeof line !== "number" || !Number.isInteger(line) || line < 1) continue;

    const title = titleMatch[1].trim();
    const priority = Number(titleMatch[2]) as ReviewPriority;
    const fixedByHodor = notes.slice(1).some(
      (n) =>
        n.author?.username === botUser &&
        typeof n.body === "string" &&
        getFixedMarker(n.body)?.fingerprint === fingerprint,
    );
    const humanReplies = notes.slice(1).filter(
      (n) => !n.system && typeof n.body === "string" && !n.body.includes("<!-- hodor"),
    );
    const resolved = first.resolved === true;

    const key = `${pos.base_sha}:${pos.head_sha}`;
    const bucket = byCommitPair.get(key) ?? {
      base: pos.base_sha,
      head: pos.head_sha,
      expected: [],
      traps: [],
      notes: [],
    };
    byCommitPair.set(key, bucket);

    if (fixedByHodor && priority <= maxExpectedPriority) {
      // Deduplicate same path+line in expectedFindings
      const already = bucket.expected.some(
        (e) => e.path === filePath && e.lineRange && Math.abs(e.lineRange.start - line) <= 3,
      );
      if (!already) {
        bucket.expected.push({
          path: filePath,
          keywords: [],
          anyKeywords: extractKeywordGroups(title),
          lineRange: { start: line, end: line },
          maximumPriority: Math.min(3, priority + 1) as ReviewPriority,
        });
        bucket.notes.push(`TP(${title})`);
      }
    } else if (resolved && !fixedByHodor && (humanReplies.length > 0 || priority === 3)) {
      const already = bucket.traps.some((t) => t.path === filePath && Math.abs(t.line - line) <= 3);
      if (!already) {
        if (autoTraps) bucket.traps.push({ path: filePath, line });
        bucket.notes.push(`${autoTraps ? "TRAP" : "TRAP-CANDIDATE"}(${title} @ ${filePath}:${line})`);
      }
    }
  }

  for (const bucket of byCommitPair.values()) {
    if (bucket.expected.length === 0 && bucket.traps.length === 0) {
      if (bucket.notes.length > 0) {
        console.error(`${project} !${mr} (${bucket.head.slice(0, 8)}): ${bucket.notes.join("; ")}`);
      }
      continue;
    }
    if (!ensureCommit(bareRepo, bucket.base) || !ensureCommit(bareRepo, bucket.head)) {
      console.error(`Skipping ${project} !${mr} (${bucket.head.slice(0, 8)}): commit unavailable in repo`);
      continue;
    }
    const slug = project.replace(/[^a-zA-Z0-9]+/g, "-").toLowerCase();
    const id = `${slug}-mr${mr}-${bucket.head.slice(0, 8)}`;
    const payload = {
      id,
      description: `${mrInfo.title ?? `MR !${mr}`} [${bucket.expected.length} expected, ${bucket.traps.length} trap(s)]`,
      repo: relative(outDir, bareRepo),
      base: bucket.base,
      head: bucket.head,
      expectedFindings: bucket.expected,
      trapFindings: bucket.traps,
    };
    parseEvalCase(payload, `${id}.json`);
    const filePath = join(outDir, `${id}.json`);
    writeFileSync(filePath, `${JSON.stringify(payload, null, 2)}\n`, "utf-8");
    console.log(`Wrote ${filePath} (${bucket.notes.join("; ")})`);
    written++;
  }
}

console.error(`Harvested ${written} eval case(s) into ${outDir}`);

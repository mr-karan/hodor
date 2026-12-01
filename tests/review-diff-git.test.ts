import { execFileSync } from "node:child_process";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import {
  findLatestReviewBase,
  getReviewDiffArgs,
  resolveRewrittenSnapshotDiffFrom,
} from "../src/review-diff.js";
import type { TrustedHodorNote } from "../src/types.js";

function git(cwd: string, ...args: string[]): string {
  return execFileSync("git", args, { cwd, encoding: "utf-8" }).trim();
}

function noteFor(sha: string): TrustedHodorNote[] {
  return [{
    body: `<!-- hodor:sha:${sha} -->\n<!-- hodor-review -->`,
    created_at: "2026-12-01T10:00:00Z",
    provenance: "hodor",
  }];
}

describe("rewritten snapshot delta against real git", () => {
  let repo: string;

  beforeEach(() => {
    repo = mkdtempSync(join(tmpdir(), "hodor-review-diff-git-"));
    git(repo, "init", "--initial-branch=main");
    git(repo, "config", "user.email", "test@example.invalid");
    git(repo, "config", "user.name", "Test");
    writeFileSync(join(repo, "feature.ts"), "export const a = 1;\n", "utf-8");
    writeFileSync(join(repo, "target.ts"), "export const t = 1;\n", "utf-8");
    git(repo, "add", ".");
    git(repo, "commit", "-m", "base");
  });

  afterEach(() => {
    rmSync(repo, { recursive: true, force: true });
  });

  it("diffs directly from previousReviewSha on a same-base amend/force-push", async () => {
    const baseSha = git(repo, "rev-parse", "HEAD");
    git(repo, "checkout", "-b", "feat");
    writeFileSync(join(repo, "feature.ts"), "export const a = 1;\nexport const first = true;\n", "utf-8");
    writeFileSync(join(repo, "extra.ts"), "export const extra = 1;\n", "utf-8");
    git(repo, "add", ".");
    git(repo, "commit", "-m", "first review");
    const prevSha = git(repo, "rev-parse", "HEAD");

    // Author amends the commit (fixing one line in extra.ts, keeping feature.ts untouched)
    writeFileSync(join(repo, "extra.ts"), "export const extra = 2;\n", "utf-8");
    git(repo, "add", "extra.ts");
    git(repo, "commit", "--amend", "-m", "amended fix");

    const found = await findLatestReviewBase(noteFor(prevSha), repo, {
      currentBaseSha: baseSha,
      targetBranchSha: baseSha,
    });
    expect(found).toEqual({ sha: prevSha, mode: "snapshot", diffFrom: prevSha });

    const diffArgs = getReviewDiffArgs({
      platform: "gitlab",
      targetBranch: "main",
      diffBaseSha: baseSha,
      previousReviewSha: found?.sha,
      reviewDiffMode: found?.mode,
      snapshotDiffFrom: found?.diffFrom,
    });
    const diff = git(repo, ...diffArgs);
    expect(diff).toContain("extra.ts");
    expect(diff).toContain("-export const extra = 1;");
    expect(diff).toContain("+export const extra = 2;");
    expect(diff).not.toContain("feature.ts");
  });

  it("excludes target-branch commits across a clean rebase via git merge-tree", async () => {
    const oldBase = git(repo, "rev-parse", "HEAD");
    git(repo, "checkout", "-b", "feat");
    writeFileSync(join(repo, "feature.ts"), "export const a = 1;\nexport const reviewed = true;\n", "utf-8");
    writeFileSync(join(repo, "fixme.ts"), "export const bug = true;\n", "utf-8");
    git(repo, "add", ".");
    git(repo, "commit", "-m", "reviewed MR commit");
    const prevSha = git(repo, "rev-parse", "HEAD");

    // Advance main with an unrelated commit
    git(repo, "checkout", "main");
    writeFileSync(join(repo, "target.ts"), "export const t = 2;\nexport const targetOnly = true;\n", "utf-8");
    git(repo, "add", "target.ts");
    git(repo, "commit", "-m", "target branch work");
    const newBase = git(repo, "rev-parse", "HEAD");

    // Rebase feat onto newBase and fix fixme.ts
    git(repo, "checkout", "feat");
    git(repo, "rebase", "main");
    writeFileSync(join(repo, "fixme.ts"), "export const bug = false;\n", "utf-8");
    git(repo, "add", "fixme.ts");
    git(repo, "commit", "--amend", "-m", "rebased + fixed");

    const found = await findLatestReviewBase(noteFor(prevSha), repo, {
      currentBaseSha: newBase,
      targetBranchSha: newBase,
    });
    expect(found?.mode).toBe("snapshot");
    expect(found?.sha).toBe(prevSha);
    expect(found?.diffFrom).toMatch(/^[a-f0-9]{40}$/);
    expect(found?.diffFrom).not.toBe(prevSha);

    const diffArgs = getReviewDiffArgs({
      platform: "gitlab",
      targetBranch: "main",
      diffBaseSha: newBase,
      previousReviewSha: found?.sha,
      reviewDiffMode: found?.mode,
      snapshotDiffFrom: found?.diffFrom,
    });
    const diff = git(repo, ...diffArgs);
    // Only the post-review fix appears; target-branch commits and already-reviewed hunks cancel out.
    expect(diff).toContain("fixme.ts");
    expect(diff).toContain("-export const bug = true;");
    expect(diff).toContain("+export const bug = false;");
    expect(diff).not.toContain("target.ts");
    expect(diff).not.toContain("targetOnly");
    expect(diff).not.toContain("feature.ts");
  });

  it("falls back to full MR diff when a rebase had merge conflicts", async () => {
    const oldBase = git(repo, "rev-parse", "HEAD");
    git(repo, "checkout", "-b", "feat");
    writeFileSync(join(repo, "feature.ts"), "export const a = 100;\n", "utf-8");
    git(repo, "add", "feature.ts");
    git(repo, "commit", "-m", "feat edit");
    const prevSha = git(repo, "rev-parse", "HEAD");

    // Conflicting edit on main
    git(repo, "checkout", "main");
    writeFileSync(join(repo, "feature.ts"), "export const a = 200;\n", "utf-8");
    git(repo, "add", "feature.ts");
    git(repo, "commit", "-m", "main conflicting edit");
    const newBase = git(repo, "rev-parse", "HEAD");

    // Simulate resolved rebase on top of newBase
    git(repo, "checkout", "-B", "feat", newBase);
    writeFileSync(join(repo, "feature.ts"), "export const a = 300;\n", "utf-8");
    git(repo, "add", "feature.ts");
    git(repo, "commit", "-m", "resolved conflict");

    const diffFrom = await resolveRewrittenSnapshotDiffFrom({
      workspacePath: repo,
      previousSha: prevSha,
      currentBaseSha: newBase,
      targetBranchSha: newBase,
    });
    expect(diffFrom).toBeUndefined();
    expect(oldBase).not.toBe(newBase);
  });
});

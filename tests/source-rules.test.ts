import { readdirSync, readFileSync, statSync } from "node:fs";
import { join, relative } from "node:path";
import ts from "typescript";
import { describe, expect, it } from "vitest";

const ROOT = join(import.meta.dirname, "..");

// Hard boundaries only: the gh/glab/git subprocesses and the Pi session that
// fronts the LLM. Everything else runs for real, so SDK drift fails a test.
const MOCKABLE_MODULES = new Set([
  "../src/utils/exec.js",
  "node:child_process",
  "@earendil-works/pi-coding-agent",
]);

function sourceFiles(dir: string): ts.SourceFile[] {
  return readdirSync(join(ROOT, dir)).flatMap((name) => {
    const path = join(dir, name);
    if (statSync(join(ROOT, path)).isDirectory()) return sourceFiles(path);
    if (!path.endsWith(".ts")) return [];
    return [ts.createSourceFile(path, readFileSync(join(ROOT, path), "utf-8"), ts.ScriptTarget.ES2022, true)];
  });
}

/** `path:line` of every node in `dirs` that `matches` accepts. */
function locate(dirs: string[], matches: (node: ts.Node, file: ts.SourceFile) => boolean): string[] {
  const hits: string[] = [];
  for (const file of dirs.flatMap(sourceFiles)) {
    const visit = (node: ts.Node): void => {
      if (matches(node, file)) {
        const { line } = file.getLineAndCharacterOfPosition(node.getStart());
        hits.push(`${relative(ROOT, join(ROOT, file.fileName))}:${line + 1}`);
      }
      ts.forEachChild(node, visit);
    };
    visit(file);
  }
  return hits;
}

describe("source rules", () => {
  it("has no `any` type", () => {
    expect(locate(["src", "scripts"], (node) => node.kind === ts.SyntaxKind.AnyKeyword)).toEqual([]);
  });

  it("has no non-null `!` assertion", () => {
    expect(locate(["src", "scripts"], (node) => ts.isNonNullExpression(node))).toEqual([]);
  });

  // A double cast hides an SDK rename from the compiler: the Bedrock stream
  // hook stayed dead from 0.7.0 to 0.7.7 that way. Narrow with a guard instead.
  it("has no `as unknown as` double cast", () => {
    expect(
      locate(["src", "scripts"], (node) =>
        ts.isAsExpression(node) &&
        ts.isAsExpression(node.expression) &&
        node.expression.type.kind === ts.SyntaxKind.UnknownKeyword),
    ).toEqual([]);
  });

  it("creates trusted Hodor notes only in src/provenance.ts", () => {
    expect(
      locate(["src"], (node, file) =>
        file.fileName !== join("src", "provenance.ts") &&
        ts.isPropertyAssignment(node) &&
        node.name.getText(file) === "provenance" &&
        ts.isStringLiteral(node.initializer) &&
        node.initializer.text === "hodor"),
    ).toEqual([]);
  });

  it("mocks only hard boundaries in tests", () => {
    expect(
      locate(["tests"], (node) =>
        ts.isCallExpression(node) &&
        /^vi\.(mock|doMock)$/.test(node.expression.getText()) &&
        !(ts.isStringLiteral(node.arguments[0]) && MOCKABLE_MODULES.has(node.arguments[0].text))),
    ).toEqual([]);
  });
});

# Hodor

An AI code reviewer for GitHub, GitLab and Gitea/Forgejo, on the Pi coding-agent SDK. The main deployment is GitLab CI through a shared template. The module map and the security model are in `README.md`.

`just check` runs the typecheck and the tests, and `tests/source-rules.test.ts` holds the mechanical style rules. `bun run eval` makes paid model calls.

## Judgment the checks cannot make

- Use `as` only to narrow untyped external data behind a guard.
- Validate at the boundary (CLI input, environment, files, platform APIs). An error names the input and never echoes a secret or file contents.
- Test with real temp files and real Pi objects. A test that fakes the SDK cannot catch SDK drift, so each SDK hook needs one test against the real SDK type.
- The reviewed diff is untrusted and can steer the model. Do not add an agent tool that runs commands, reads untracked paths or inherits `process.env`.
- To upgrade Pi, read the release notes of every version in between, then check each API Hodor calls against the new `.d.ts` files.
- External PRs are merged with a merge commit.

## Release

1. Bump `version` in `package.json`, commit `chore(release): X.Y.Z` on `main`, push `main`, then push tag `vX.Y.Z`. The tag publishes the image and the npm package.
2. When both workflows succeed, run `gh release create vX.Y.Z --title vX.Y.Z --generate-notes --latest`. No workflow does this.
3. Bump the pinned image in every CI template that pins Hodor, and run that template's checks.

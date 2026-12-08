# Release Policy | Release 规则

> Published releases are immutable. Fixes are new versions, never silent overwrites.
> 已发布 Release 不可覆盖；修正只能发新版本，不得静默改写。

## Rules | 规则

1. **Immutable tags | 不可变标签**: Once a tag (e.g. `v0.1.0`) is published, it must never be
   moved, deleted, or re-pointed. A correction is a new tag (`v0.1.1`).
   Tag 一旦发布，不得移动、删除或改指向；修正用新 tag。
2. **No force-publish | 禁止强推**: `git push --force` to the default branch is forbidden.
   禁止对默认分支强推。
3. **Release notes required | 必须有 Release Notes**: Every release states what changed, why,
   the corresponding experiment, and the source hashes it contains.
   每个 Release 说明改了什么、为什么、对应实验与所含源码哈希。
4. **Provenance check | 来源核验**: Before publishing, verify hashes in `EXPERIMENTS.md` match
   the files in the release.
   发布前核验 EXPERIMENTS.md 中哈希与 Release 内文件一致。
5. **Attribution preserved | 署名保留**: Rewrites that erase authors or changelog entries are
   not permitted.
   不得通过重写历史抹除作者或变更记录。

## Published releases | 已发布 Release

| Tag | Date | Notes | Immutable |
|---|---|---|---|
| `v0.1.0` | 2026-12-08 | Initial research release (SXPL core + ACT + shadow + prototypes) | yes |

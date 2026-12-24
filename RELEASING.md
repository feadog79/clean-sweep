# Releasing Pedestal RF

Tracking issue for activating the live FCC LMS dataset: https://github.com/jw7997/pedestal-rf/issues/1

## First Release Checklist

1. **Make the repository public** in GitHub (**Settings > General > Danger Zone > Change visibility**). GitHub Pages and the macOS release runners require a public repository on standard free plans.
2. **Enable GitHub Pages** under **Settings > Pages > Build and deployment > Source: GitHub Actions**.
3. **Run `update-lms-tv` once manually** from the **Actions** tab and confirm `https://jw7997.github.io/pedestal-rf/tv_stations.json.gz` downloads cleanly.
4. **Verify inside Pedestal RF**: open the app, run a ZIP lookup in the **Overlays** popover, and confirm the status box shows `Source: FCC LMS, <YYYY-MM-DD>`.
5. **Confirm version and changelog**: verify `project.version` in `pyproject.toml` matches the newest numbered section heading in `CHANGELOG.md` (below `## [Unreleased]`).
6. **Tag and push**:
   ```bash
   git tag v0.3.0
   git push origin main --tags
   ```
   The release workflow validates that the tag matches `pyproject.toml`, checks that the live LMS dataset on GitHub Pages is valid and under 14 days old, builds Windows and macOS artifacts, computes `SHA256SUMS.txt`, and publishes the prerelease with notes extracted from `CHANGELOG.md`.
7. **Test real Gatekeeper quarantine**: download **both** `.dmg` files from GitHub Releases (`arm64` on Apple Silicon, `x86_64` on Intel) and verify the **System Settings > Privacy & Security > Open Anyway** flow. Locally built bundles do not trigger Gatekeeper.

## Ongoing Releases

1. Update `project.version` in `pyproject.toml`.
2. Add a matching `## [X.Y.Z] - YYYY-MM-DD` section to `CHANGELOG.md`.
3. Commit, tag `vX.Y.Z`, and push the tag.
4. If GitHub Actions has no Intel macOS runner available, build on an Intel Mac with `./packaging/build_macos_intel.sh` and upload `dist/Pedestal-RF-X.Y.Z-macos-x86_64.dmg` manually to the release.

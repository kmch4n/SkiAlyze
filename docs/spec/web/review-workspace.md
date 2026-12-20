# Review workspace and visual design

**Status: Proposed (to-be) for the broader release; first Windows alpha Accepted (to-be) in [its implementation contract](alpha-implementation-contract.md) and [exact alpha UI contract](alpha-ui-contract.md).** This is the UI contract for a skiing analysis instrument, not a marketing landing page. The [product requirements](product.md) determine scope and the [data contract](analysis-data-and-media.md) determines what may be displayed.

**Updated direction:** [SNS-02](../portrait-default-and-score-retirement.md#2-aggregate-score-retirement-sns-02) withdraws the proposed score display and score timeline below. The actual alpha already omits them. Future release review should emphasize source footage, pose, angles, turns, and edge indicators; no highest-score candidate is promised.

## Design direction (WEB-U01)

A ski coach should recognize a video review workspace at first sight. The visual identity comes from alpine photography supplied by the user's footage, crisp technical typography, restrained mountain-inspired colors and the rhythm of a video editing timeline. Do not use decorative mountain illustrations over the footage. The screen is a tool for studying skiing, not an AI dashboard.

Prefer a neutral cool-charcoal review surface (example #171D24), snow/off-white text (#F1F5F7), subtle slate dividers, glacier-blue active controls (#80BCE6) and restrained safety amber for caution. Library/settings can use the same theme or an equivalent accessible light theme; actual tokens and contrast are verified at implementation. Use a humanist/neutral sans with tabular numerals for timecodes and angles, system fallback and locally bundled fonts only if licensing is documented. Use one icon family with accessible labels. 4/8 px spacing rhythm, compact toolbars, modest radii, visible focus and clear selected states. Avoid gradients, purple AI accents, glassmorphism, gratuitous animation, oversized empty cards, excessive rounded pills, emoji-as-icons, decorative badges, generic KPI tiles, stock ski photography and filler headings. Color must never be the only indication of grade/status.

Use shared primitives and design tokens rather than a new styling system per view. A coding agent may use a vetted frontend-design skill if available; inspect its source/licensing and pin its revision before adding it to repository tooling. A skill is not a normative design source and cannot override these requirements. Do not add unreviewed instructions or a dependency merely to generate aesthetics. The canonical artifact for design review is an actual fixture-backed screenshot and interaction test, not generated mockup art.

## Information architecture (WEB-U02)

| View | Primary purpose |
| --- | --- |
| Library | Imported clips, thumbnails, run counts, statuses, search by display name, recent work; clear empty and invalid-media states. |
| Import/configuration | File choice/drop, metadata, model availability, mode, target strategy, requested vs effective device, advanced parameters behind disclosure. |
| Jobs | Queue, current phase, progress, cancellation, errors, retry; persistent compact status in navigation. |
| Review | Large video/image, transport, timeline, frame-specific analysis inspector, view toggles and export. |
| Settings | Local workspace status, model/device readiness and diagnostics; no account or cloud settings. |

Routes may use /library, /jobs, /review/:runId and /settings; direct reload must restore the selected run or a meaningful not-found state. No mandatory sign-in or onboarding carousel. Start in Library, with a single obvious import action. New analysis is separate from opening existing analysis. Show confirmation for deletion and cancellation; preserve user-entered configuration on validation errors. Page navigation must not interrupt running jobs.

For the alpha, implement `/library`, `/import`, `/jobs`, and `/review/:runId`, with Settings limited to read-only workspace/model readiness in the Library menu. Library has one import action and asset cards with original filename, duration, dimensions and run status; a `probe_validated` asset with no jobs or an `invalid` asset with only failed/cancelled jobs has a confirmation-backed Cleanup action. Import accepts one file, shows probe validation before the fixed YOLO26/standard/longest config, read-only 5% minimum median target-height rule and auto/CPU/CUDA device choice, then submits once using an idempotency key. Jobs show queued/running/terminal state, stage counts, Cancel and reload recovery; no Retry control. Review has original-video playback with sound and no geometry, plus a separate exact-frame slider, Prev/Next and pose/target-box toggles that operate only on the paused persisted JPEG. There is no score, angle, timeline, export, playback speed control or follow-crop control in this slice. A missing pose, selected target or exact frame produces a clear state without reusing old geometry. See [WEB-ALPHA-01–04](alpha-implementation-contract.md#product-boundary-web-alpha-01) for the accepted boundary.

## Review layout (WEB-U03)

At a desktop viewport around 1440x900, use a compact top bar (clip name, model/device, export), a dominant media stage on the left/center and a narrow inspector on the right (roughly 300 px, resizable if feasible). Under the stage, aligned transport controls and timecode, then a full-width or stage-aligned timeline and frame markers. At 1280x720, retain access to all primary controls without horizontal page scrolling; let the inspector scroll independently or collapse. A narrower browser may stack the inspector; mobile touch editing is not a release promise. At 200% zoom provide accessible reflow or an explicitly scrollable stage with no unreachable controls.

The following illustrates the proposed full release layout. The aggregate-score placeholders are withdrawn under SNS-02 and must not be implemented. In the pose-only alpha, numerical metrics and the timeline are absent.

```text
+----------------------------------------------------------------+
| SkiAlyze / Library      Clip name · YOLO26     [Export]         |
+---------------------------------------------+------------------+
|                                             | Frame 00:04.200  |
|                                             | Joint angles     |
|             SKI FOOTAGE                     | Left / right     |
|        (optional tracked skeleton)          | Coverage / N/A   |
|                                             | Turn/edge data   |
|                                             | Model provenance |
+---------------------------------------------+------------------+
|  Play   Prev frame   Next frame   0.5x   00:04.200 / 00:12.800 |
|  [Skeleton] [Target box] [Follow crop]     [Fit / Fullscreen]   |
+----------------------------------------------------------------+
| time / angle / turn timeline     cursor and missing-data spans |
+----------------------------------------------------------------+
```

Keep frame analysis visually subordinate to the footage. Left/right mean the skier's anatomical sides, not screen left/right. For a frontal/rear camera view, do not invert labels by guesswork. Display estimated degrees, geometry (2D image / inferred 3D), valid-metric coverage and missing reason only after the relevant measurement contract is accepted and verified; before then show pose geometry with an explicit "angles unavailable" state, never legacy values without provenance. Do not use a trophy, proficiency rank, "AI coach" claim or a universally green/red verdict. When no pose or no valid metrics, show an explicit N/A and hide stale skeleton and values. If the target is lost, display the state rather than a different person's measurements. If multiple people were detected in the clip, keep a visible "verify target" warning and identify the selected automatic target; do not imply confirmed identity. A still image hides video transport and timeline but uses the same inspector and overlay contract.

## Interactions (WEB-U04)

- Play/pause; previous/next exact frame; seek by timeline; rates 0.25x, 0.5x, 1x and 2x (if supported, otherwise disable with reason). Exact stepping pauses playback and waits for the requested decoded frame. Keep one canonical selected-frame state; cancel/discard stale media and frame-data requests.
- Space toggles playback, left/right step when paused, J/K/L optional after validation. Shortcuts are scoped to review and do not steal text input or native accessibility keys; provide labelled visible alternatives. Slider/graph keyboard access and clear focus order are required. Screen-reader descriptions include current time and frame number; high-frequency progress does not flood live regions.
- Skeleton, target box, follow crop and fit controls are independent view state; toggling never creates an inference job. Overlay lines and joint markers remain legible against white snow and dark clothing using outline/contrast, not neon clutter. Avoid rendering low-visibility joints as confident observations.
- Timeline supports selecting a joint metric and its unit, discontinuities at missing frames, exact frame jumps and bounded data. Do not smooth across missing values or imply measurements where none exist. No aggregate score or highest-score candidate is shown ([SNS-02](../portrait-default-and-score-retirement.md)).
- Jobs display current stage, counts or indeterminate progress, requested/resolved device, cancellation-in-progress, explicit terminal outcome and recoverable error. UI reload gets authoritative server state; retry is not resubmission of the same idempotency key.
- Export preview reflects selected overlay/crop/audio options, indicates background rendering, and only offers download after validated completion. Show available disk space/limits where known; never imply a file has been written before success.
- All async views define loading, empty, stale/disconnected, error and success states. Use concise actionable copy, not generic AI-generated prose. The initial locale is `ja-JP`; model names, technical codes and diagnostic logs retain their original identifiers. Keep localized UI strings in resources outside components so later English support does not require rewriting views. Use local date/time display while preserving UTC stored times.

## Accessibility and review quality (WEB-U05)

Target WCAG 2.2 AA for application UI (contrast, keyboard, labels, focus, no color-only meanings, reduced motion). Test manually where automation cannot establish conformance. Use Playwright fixture screenshots on 1440x900 and 1280x720, plus zoom/keyboard and light-snow/dark-clothing footage cases. A reviewer checks visual hierarchy, typography, crop alignment, dense but readable controls, no unnecessary cards or decorative chrome, and clear missing-data states. Screenshots must use synthetic or consented media and reproducible fixture records; no private ski footage committed without permission.

Design review must compare the library, active job, failure, and completed review states together. Do not ship a polished happy path with inaccessible or misleading error states. Performance and frame accuracy gates are in [delivery-and-verification.md](delivery-and-verification.md).

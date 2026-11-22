---
type: project
agent: codex
status: active
created: 2026-10-28
tags:
  - asignx
  - machine-learning
---
# ASignX Machine Learning - Project Memory - 2026-10-28

This is a factual handoff for the archived conversation, not a new accuracy assessment. Companion earlier snapshot: [[agents/codex/projects/asignx-machine-learning/project-memory-2026-10-27|October 27 project archive]]. Historical messages remain in [[agents/codex/projects/asignx-machine-learning/chat-history-2026-10-28|Full chat history]]. Latest decisions supersede older instructions.

## Goal and supported scope

Recognize isolated static ASL letters, dynamic J/Z, and eventually isolated static/dynamic words. Conversational translation, sentence CTC training, and LLM refinement are outside the current scope. Target vocabulary plan: 24 static letters, J/Z, LOVE, HELLO, THANK_YOU, PLEASE, SORRY, YES, NO, HELP. Only the 26 alphabet letters plus HELLO are included in the current combined pilot; other words have not been added in this chat.

Workspace: `C:\Users\Xyan\Desktop\Applications\ASignX ML`.

## Current test models and launchers

- Static alphabet: `ml/models/sign_classifier_canonical.pth` (24 classes).
- Dynamic candidate: `output/pilot-training/20261027T014944Z-reviewed-live-hello-3b654c/sequence_reviewed_live_hello.pth` (BACKGROUND, HELLO, J, Z).
- Current combined test: `ASignX_TestAllSigns.bat`. It includes the candidate, sign-form guardrails, and post-gesture static handoff control.
- Earlier training-v2 model remains available: `output/pilot-training/20261026T235757Z-training-v2-f5ac65/sequence_training_v2.pth`. Original default/deployment launchers were not promoted automatically.
- Candidate data snapshot: 94 clips, 72 train / 11 validation / 11 reserved test; 43 HELLO, 32 BACKGROUND, 9 J, 10 Z in total. Includes 13 reviewed HELLO and 5 return movements from one diagnostic visit in training only. Fit results on those clips are not independent accuracy.
- Data is primarily one reported signer using the left hand. No broad multi-person accuracy claim is supported.

## Important decisions and corrections

1. HELLO was initially defined to include salutes and greeting waves. The later pilot request narrowed the form to an open-hand forehead salute. Existing wave-inclusive annotations were not automatically converted to BACKGROUND. Landmark proximity cannot prove physical contact.
2. Short recognizable greetings are not automatically negative examples. Earlier instructions to label all partial HELLO movements BACKGROUND were withdrawn. Use UNSURE when content is ambiguous.
3. A folded-across-palm thumb is one valid B form. Relaxed-thumb B variants can also be valid. Do not relabel valid B samples as BACKGROUND or impose a universal folded-thumb-only rule. Reference: https://www.lifeprint.com/asl101/pages-signs/b/b.htm .
4. The temporal model sometimes followed movement without adequate handshape evidence. J pinky, Z index, and HELLO starting-location checks were added as preliminary guardrails. They are not proof of full correct J/Z trajectories and should not replace improved training/evaluation.
5. The log showed 13 confirmed B outputs shortly after HELLO. The combined launcher now consumes the moving hand's ending static label after a dynamic sign. The HUD shows Release pose until another letter stabilizes or that hand is absent for the release frames. An intentional same-shape letter needs a release between signs. This is application output timing rather than a new B training label.
6. Training should learn handshape/location/movement from clear positive examples and similar wrong-form examples. Compare a candidate with and without handshape guardrails on fresh recordings. Duplicate prevention and output timing still belong in the recognition application.

## Relevant implementation

- `ml/predict.py`: completed-gesture routing, motion gating, static stabilization, and dynamic-to-static handoff.
- `ml/gesture_acceptance.py`: generic sustained-motion evidence.
- `ml/gesture_forms.py`: optional necessary J/Z handshape and salute-start checks.
- `ml/body_context.py`: 180-feature hand/body/temple preparation and timestamp interpolation. A previous live sampling bug inserted synthetic gaps; it was fixed before the current candidate.
- `asignx/live_diagnostics.py`: per-frame logs, confirmed/static-candidate separation, optional landmark and original hand-motion traces.
- `ml/review_gesture_labels.py`: human sidecar labels, source hashes, slow stick-figure replay. Playback is deliberately 0.5x; model inputs retain original timing.
- Latest combined recognition/form/handoff check: 77 automated tests passed. Latest J/Z review-tool check: 8 passed. These do not establish live accuracy.

## ONNX and website integration

The existing exporter exports neural-network logits. Python handshape/location checks, completed-gesture capture, tracking rejection, stabilization, and post-gesture handoff do not automatically become part of the ONNX graphs. Browser inference needs matching JavaScript/TypeScript runtime logic plus the static/dynamic models and preprocessing contracts. The current browser helper does not contain all the newly added Python behavior. Website parity has not been implemented or verified. The exporter can fall back to TorchScript on ONNX failure, so verify a real ONNX artifact and runtime outputs before claiming browser readiness.

## Latest evidence

- `output/live-diagnostics/20261027T032851Z-212aa0`: five reported salutes produced five HELLO outputs. Five other captured movements were rejected; their content was not all reviewed. This is a small same-person check.
- `output/live-diagnostics/20261027T033243Z-ce7d68`: ordinary-movement check produced two Z outputs. Both reviewed captures are UNSURE after the user's correction; neither is suitable as a confirmed new negative.
- `output/live-diagnostics/20261027T034244Z-5a77e4` and `20261027T040111Z-42c6d0`: combined experiments were UNMARKED. Logs show emissions but cannot establish the intended sign or per-sign accuracy. The second includes form checks and motivated the B handoff fix; a fresh camera check of that handoff remains unverified.

## Next action - before another training run

Open `ASignX_ReviewJZTraining.bat`. Review the 19 saved accepted J/Z candidates and J/Z handshape-rejected captures from `20261027T040111Z-42c6d0`. Model scores are hidden; selection is not a correctness label.

- J: recognizable J.
- Z: recognizable Z.
- H: recognizable HELLO.
- B: BACKGROUND, ordinary movement rather than a supported dynamic sign; this key does not mean letter B.
- U: unclear, ambiguous, or possibly another sign.

Review folder: `output/label-reviews/jz-hard-cases-20261027`.
Review progress: 0/19 decisions saved at export time; counts: {}.

Then audit source hashes, tracking quality, and positive/negative labels; exclude UNSURE. Train a new isolated candidate only when useful new evidence is available. Keep all clips from a reviewed visit together and preserve earlier split membership; once used for training, that visit is not a fresh test. Evaluate with and without guardrails on a new recording session. Preserve previous checkpoints. Additional recordings may be needed if the reviewed clips do not clearly show the failure cases.

Adding THANK_YOU was proposed, then deferred at the user's request to test the existing alphabet/J/Z/HELLO together first. Do not assume THANK_YOU data was collected or a new class trained.

## Archive scope

The transcript and JSON preserve all public user/assistant messages available in two local saved segments through the vault-destination clarification. They exclude private reasoning, system/developer instructions, raw tool payloads, and automatic environment snapshots. Original source/media attachments are referenced rather than copied. This is a static snapshot, not a live sync of future messages.

## Archive destination and MCP test

The requested vault is D:\Shared memory of agents, under agents/codex/projects/asignx-machine-learning. The mistakenly created D:\Second Brain archive files and new empty folders were removed and that undo was verified. Existing vault content was preserved.

A direct read-only test of the configured obsidian-memory-vault endpoint at https://agentaemory-mcp.vercel.app/api/mcp on 2026-10-28 reached the service but returned HTTP 401 Unauthorized. A second test normalized the Authorization value to Bearer format in memory only and also returned 401. No credentials were printed or changed; no MCP tool calls or remote writes completed. The server's vault contents and save/read permissions could not be verified. This archive was saved through local filesystem access to the explicitly selected vault, not through MCP. Remote MCP visibility/sync has not been verified.

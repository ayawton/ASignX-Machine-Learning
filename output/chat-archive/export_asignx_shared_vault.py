"""Archive public user/assistant messages; never copy internal rollout records."""
from collections import Counter
from datetime import datetime,timedelta,timezone
import hashlib
import json
import re
from pathlib import Path

THREAD='01a175f3-ddf9-79e1-bde8-b205a6b7029e'
REQUEST="Can you test the MCP"
DATE='2026-10-28'
LOCAL=timezone(timedelta(hours=8))
DEST=Path('output/chat-archive')/(DATE+'-asignx-model-shared-vault')
TRANSCRIPT=Path('agents/codex/projects/asignx-machine-learning')/('chat-history-'+DATE+'.md')
MESSAGES=Path('agents/codex/projects/asignx-machine-learning/archive-'+DATE)/'chat-messages.json'
MANIFEST=Path('agents/codex/projects/asignx-machine-learning/archive-'+DATE)/'archive-manifest.json'
HANDOFF=Path('agents/codex/projects/asignx-machine-learning')/('project-memory-'+DATE+'.md')


def digest(data):return hashlib.sha256(data).hexdigest()
def write(relative,text):
    path=DEST/relative;path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(text,encoding='utf-8')


def main():
    snapshots=[];items=[]
    for path in sorted(Path('C:/Users/Xyan/.codex/sessions').rglob('*'+THREAD+'*.jsonl')):
        data=path.read_bytes();snapshots.append({'path':str(path),'snapshot_sha256':digest(data),'snapshot_bytes':len(data)})
        for line in data.decode('utf-8').splitlines():
            record=json.loads(line)
            payload=record.get('payload',{})
            if record.get('type')!='response_item' or payload.get('type')!='message':continue
            role=payload.get('role');phase=payload.get('phase')
            if role not in ('user','assistant'):continue
            if role=='assistant' and phase not in ('commentary','final_answer','final'):continue
            content=payload.get('content',[])
            text='\n'.join(c.get('text','') for c in content if c.get('type') in ('input_text','output_text','text'))
            if role=='user' and text.lstrip().startswith(('<environment_context>','<external_codex_apps_open_page>')):continue
            if not text.strip() and not content:continue
            items.append({'id':payload.get('id'),'timestamp':record.get('timestamp'),
                          'role':role,'phase':phase,'text':text,'content':content,
                          'source_segment':path.name})
    assert len(snapshots)==2,'Inspect any new source segments before archiving'
    cutoff=max(i['timestamp'] for i in items if i['role']=='user' and i['text'].strip()==REQUEST)
    seen=set();messages=[]
    for item in sorted(items,key=lambda r:r['timestamp']):
        if item['timestamp']>cutoff:continue
        identity=item['id'] or (item['timestamp'],item['role'],item['text'])
        if identity in seen:continue
        seen.add(identity);messages.append(item)
    assert messages[0]['text'].strip()=='This is for the ASignX Model'
    assert messages[-1]['text'].strip()==REQUEST
    assert all(m['role'] in ('user','assistant') for m in messages)
    counts=dict(Counter(m['role'] for m in messages))
    coverage={
        'thread_id':THREAD,'title':'This is for the ASignX Model','archived_on':DATE,
        'timezone':'Asia/Manila','cutoff_inclusive_utc':cutoff,
        'message_count':len(messages),'counts':counts,
        'assistant_phases':dict(Counter(m['phase'] for m in messages if m['role']=='assistant')),
        'scope':'All available public user messages and assistant commentary/final replies through the vault-destination clarification.',
        'excluded':'System/developer prompts, private reasoning, tool calls/results, automatic environment and open-page snapshots.',
        'history_note':'Two local saved segments are preserved chronologically. The earlier question wording/answer may represent an edited or rerun branch. Only identical message IDs are deduplicated.',
        'source_text_note':'Message text is preserved as stored, including any pre-existing encoding replacement characters. XML-style application answer wrappers are fenced in Markdown for visibility.',
        'attachments_note':'Existing attachment references remain in the text; original images/videos/files are not copied into this archive.',
        'sources':snapshots,
    }
    write(MESSAGES,json.dumps({'archive':coverage,'messages':messages},ensure_ascii=False,indent=2)+'\n')
    lines=[f'''---
type: media
agent: codex
title: "ASignX Model - Chat History"
source: Codex
created: {DATE}
thread_id: {THREAD}
tags:
  - asignx
  - machine-learning
  - chat-history
---
# ASignX Model - Chat History

Full available user/assistant transcript of **This is for the ASignX Model**.

- Archive date: {DATE}; displayed timestamps use Asia/Manila (UTC+08:00).
- Messages: **{len(messages)}** ({counts.get('user',0)} user; {counts.get('assistant',0)} assistant).
- Includes visible assistant progress updates and final replies, through the clarification selecting Shared memory of agents.
- Two locally saved segments are retained in time order, including an earlier version of a question and its answer. Historical claims and later corrections are preserved rather than silently rewritten.
- Excludes system/developer prompts, private reasoning, tool payloads, and automatic environment/page snapshots. Text is preserved as stored; any existing encoding artifacts remain.
- Attachment references are retained; original media/files have not been embedded or copied.

Current state and pending work: [[{HANDOFF.with_suffix('').as_posix()}|Project memory and next steps]].
Structured messages: [[{MESSAGES.as_posix()}|Message archive JSON]].
Provenance and hashes: [[{MANIFEST.as_posix()}|Archive manifest]].

---
''']
    for index,message in enumerate(messages,1):
        stamp=datetime.fromisoformat(message['timestamp'].replace('Z','+00:00')).astimezone(LOCAL)
        speaker='User' if message['role']=='user' else ('Assistant - progress' if message['phase']=='commentary' else 'Assistant')
        text=message['text']
        if message['role']=='user' and text.lstrip().startswith('<'):
            longest=max((len(s) for s in text.split() if s and set(s)=={'`'}),default=0)
            fence='`'*max(3,longest+1);text=f'{fence}text\n{text}\n{fence}'
        lines.append(f'\n## {index:03d} - {speaker} - {stamp:%Y-%m-%d %H:%M:%S} +08:00\n\n{text}\n')
    write(TRANSCRIPT,'\n'.join(lines))
    review=Path('output/label-reviews/jz-hard-cases-20261027/label_review.json')
    decisions=json.loads(review.read_text(encoding='utf-8')).get('decisions',{}) if review.exists() else {}
    progress=f'{len(decisions)}/19 decisions saved at export time; counts: {dict(Counter(d["review_label"] for d in decisions.values()))}.'
    handoff=f'''---
type: project
agent: codex
status: active
created: {DATE}
tags:
  - asignx
  - machine-learning
---
# ASignX Machine Learning - Project Memory - 2026-10-28

This is a factual handoff for the archived conversation, not a new accuracy assessment. Companion earlier snapshot: [[agents/codex/projects/asignx-machine-learning/project-memory-2026-10-27|October 27 project archive]]. Historical messages remain in [[{TRANSCRIPT.with_suffix('').as_posix()}|Full chat history]]. Latest decisions supersede older instructions.

## Goal and supported scope

Recognize isolated static ASL letters, dynamic J/Z, and eventually isolated static/dynamic words. Conversational translation, sentence CTC training, and LLM refinement are outside the current scope. Target vocabulary plan: 24 static letters, J/Z, LOVE, HELLO, THANK_YOU, PLEASE, SORRY, YES, NO, HELP. Only the 26 alphabet letters plus HELLO are included in the current combined pilot; other words have not been added in this chat.

Workspace: `C:\\Users\\Xyan\\Desktop\\Applications\\ASignX ML`.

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
Review progress: {progress}

Then audit source hashes, tracking quality, and positive/negative labels; exclude UNSURE. Train a new isolated candidate only when useful new evidence is available. Keep all clips from a reviewed visit together and preserve earlier split membership; once used for training, that visit is not a fresh test. Evaluate with and without guardrails on a new recording session. Preserve previous checkpoints. Additional recordings may be needed if the reviewed clips do not clearly show the failure cases.

Adding THANK_YOU was proposed, then deferred at the user's request to test the existing alphabet/J/Z/HELLO together first. Do not assume THANK_YOU data was collected or a new class trained.

## Archive scope

The transcript and JSON preserve all public user/assistant messages available in two local saved segments through the vault-destination clarification. They exclude private reasoning, system/developer instructions, raw tool payloads, and automatic environment snapshots. Original source/media attachments are referenced rather than copied. This is a static snapshot, not a live sync of future messages.
'''
    write(HANDOFF,handoff)
    coverage['artifacts']={str(p):{'sha256':digest((DEST/p).read_bytes()),'bytes':(DEST/p).stat().st_size}
                           for p in [TRANSCRIPT,MESSAGES,HANDOFF]}
    write(MANIFEST,json.dumps(coverage,ensure_ascii=False,indent=2)+'\n')
    # Verify the structured archive and human transcript contain every exported
    # message, with no hidden message roles or dropped text.
    saved=json.loads((DEST/MESSAGES).read_text(encoding='utf-8'))
    assert len(saved['messages'])==len(messages)
    transcript=(DEST/TRANSCRIPT).read_text(encoding='utf-8')
    assert len(re.findall(r'^## \d{3} - (?:User|Assistant(?: - progress)?) - \d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} \+08:00$',transcript,re.M))==len(messages)
    assert all(m['text'] in transcript for m in messages)
    assert all(digest((DEST/relative).read_bytes())==info['sha256'] for relative,info in coverage['artifacts'].items())
    print(json.dumps({'staged':str(DEST.resolve()),'count':len(messages),'roles':counts,
                      'files':[str(p) for p in [TRANSCRIPT,MESSAGES,MANIFEST,HANDOFF]],'pending_review':progress},ensure_ascii=False))


if __name__=='__main__':main()

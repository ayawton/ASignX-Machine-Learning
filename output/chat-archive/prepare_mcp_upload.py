import json,re,hashlib
from pathlib import Path

root=Path('output/chat-archive/2026-10-29-asignx-model-shared-vault/agents/codex/projects/asignx-machine-learning')
data=json.loads((root/'archive-2026-10-29/chat-messages.json').read_text(encoding='utf-8'))
messages=data['messages']
parts=[]; current=''
for index,m in enumerate(messages,1):
    block=f"\n## {index:03d} - {m['role']} - {m['timestamp']}\n\n{m['text']}\n"
    if current and len(current)+len(block)>18000:
        parts.append(current);current=''
    current+=block
if current:parts.append(current)
base='projects/asignx-machine-learning'
notes=[]
for i,part in enumerate(parts,1):
    notes.append({'relative_path':f'{base}/chat-archive-2026-10-29/part-{i:02d}','content':f'# ASignX chat history — part {i}/{len(parts)}\n\nHistorical conversation; later corrections may supersede earlier claims.\n'+part})
links='\n'.join(f'- [[agents/codex/{n["relative_path"]}|Part {i:02d}]]' for i,n in enumerate(notes,1))
index=f'''# ASignX Model — complete available chat history

Snapshot: 2026-10-29, Asia/Manila. Thread: {data['archive']['thread_id']}.
Contains {len(messages)} public messages ({sum(m['role']=='user' for m in messages)} user, {sum(m['role']=='assistant' for m in messages)} assistant), including progress updates, through the latest request to save this chat to the MCP vault.
Messages are preserved in order across the two available local session segments. Earlier edited/rerun wording is retained. Original message text is preserved, including existing encoding artifacts.
Excludes private reasoning, system/developer instructions, tool payloads, automatic page/environment snapshots. Attachment references are retained; original media are not uploaded. This is a dated snapshot, not automatic future synchronization.

Context: [[agents/codex/{base}/project-memory-2026-10-29]].

{links}
'''
handoff=(root/'project-memory-2026-10-29.md').read_text(encoding='utf-8')
handoff+='''

## Latest MCP authentication correction — 2026-10-29

The server is configured locally as agentaemory. It uses bearer_token_env_var, whose value names an environment variable rather than containing the token itself. The variable existed in Windows user settings but was absent from the running process. An earlier direct probe only loaded static headers and therefore sent no configured environment token; its 401 did not establish invalid credentials. After the authorized app restart, the variable became available. A corrected authenticated initialize and tools/list succeeded (obsidian-agent-memory 1.0.0). Native search_memory, read_memory_note, save_memory_note and append_memory_log are now available. The existing 2026-10-27 project note was read through MCP to confirm the intended project destination. This dated archive is being saved through MCP; earlier local-only/401 statements describe historical attempts.

The full transcript is indexed in [[agents/codex/projects/asignx-machine-learning/chat-history-2026-10-29]]. Preserve earlier notes. Current next ML task remains human review of the 19 J/Z hard cases; the exporter found 0/19 saved decisions. No new model training or live recognition validation was performed during vault archival.
'''
notes.extend([{'relative_path':f'{base}/chat-history-2026-10-29','content':index},{'relative_path':f'{base}/project-memory-2026-10-29','content':handoff}])
Path('output/chat-archive/mcp-upload-2026-10-29.json').write_text(json.dumps(notes,ensure_ascii=False),encoding='utf-8')
print(json.dumps({'messages':len(messages),'parts':len(parts),'notes':len(notes)}))

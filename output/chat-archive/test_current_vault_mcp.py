"""Read-only MCP handshake/discovery probe. Credentials never enter output."""
import json
from pathlib import Path
import tomllib
import urllib.request
import urllib.error
import argparse
import os


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):raise ValueError('Unexpected redirect refused')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--normalize-bearer',action='store_true')
    args=parser.parse_args()
    settings=tomllib.loads(Path('C:/Users/Xyan/.codex/config.toml').read_text(encoding='utf-8'))['mcp_servers']['agentaemory']
    url=settings['url']
    if url!='https://agentaemory-mcp.vercel.app/api/mcp':raise ValueError('Unexpected endpoint')
    headers=dict(settings.get('http_headers',{}))
    token_env=settings.get('bearer_token_env_var')
    if token_env:
        token=os.environ.get(token_env)
        if not token:
            print(json.dumps({'initialized':False,'failure':'missing_token_environment_variable','writes_performed':False}))
            raise SystemExit(5)
        headers['Authorization']='Bearer '+token
    if args.normalize_bearer:
        key=next((k for k in headers if k.lower()=='authorization'),None)
        if key:
            value=headers[key].strip()
            if value.lower().startswith('bearer '):value=value[7:].strip()
            headers[key]='Bearer '+value
    headers.update({'Content-Type':'application/json','Accept':'application/json, text/event-stream'})
    opener=urllib.request.build_opener(NoRedirect())
    def rpc(payload):
        request=urllib.request.Request(url,data=json.dumps(payload).encode('utf-8'),headers=headers,method='POST')
        with opener.open(request,timeout=20) as response:
            if response.headers.get('Mcp-Session-Id'):headers['Mcp-Session-Id']=response.headers['Mcp-Session-Id']
            body=response.read(2_000_000).decode('utf-8')
        if not body.strip():return {}
        if body.lstrip().startswith('{'):return json.loads(body)
        records=[]
        for block in body.replace('\r\n','\n').split('\n\n'):
            data='\n'.join(line[5:].strip() for line in block.splitlines() if line.startswith('data:'))
            if data:records.append(json.loads(data))
        return next((r for r in records if r.get('id')==payload.get('id')),records[-1] if records else {})
    try:
        init=rpc({'jsonrpc':'2.0','id':1,'method':'initialize','params':{
            'protocolVersion':'2025-03-26','capabilities':{},
            'clientInfo':{'name':'vault-readonly-probe','version':'1.0'}}})
        if 'error' in init:raise ValueError('MCP initialize returned a protocol error')
        result=init['result'];headers['MCP-Protocol-Version']=result['protocolVersion']
        rpc({'jsonrpc':'2.0','method':'notifications/initialized'})
        listing=rpc({'jsonrpc':'2.0','id':2,'method':'tools/list','params':{}})
        if 'error' in listing:raise ValueError('MCP tools/list returned a protocol error')
        tools=listing['result']['tools']
        report={'endpoint':url,'initialized':True,'protocol_version':result['protocolVersion'],
                'temporary_bearer_normalization':args.normalize_bearer,
                'server_info':result.get('serverInfo'),'tools':[{'name':t['name'],'inputSchema':t.get('inputSchema',{})} for t in tools],
                'writes_performed':False}
        target=Path('output/chat-archive/mcp-test-2026-10-28.json')
        target.write_text(json.dumps(report,indent=2),encoding='utf-8')
        print(json.dumps(report,indent=2))
    except urllib.error.HTTPError as error:
        print(json.dumps({'initialized':False,'http_status':error.code,'endpoint':url,'writes_performed':False}))
        raise SystemExit(2)
    except urllib.error.URLError:
        print(json.dumps({'initialized':False,'failure':'network_connection','endpoint':url,'writes_performed':False}))
        raise SystemExit(3)
    except (TimeoutError,ValueError,KeyError):
        print(json.dumps({'initialized':False,'failure':'timeout_or_protocol_error','endpoint':url,'writes_performed':False}))
        raise SystemExit(4)


if __name__=='__main__':main()


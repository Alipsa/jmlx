import concurrent.futures,hashlib,json,sys,urllib.request,zipfile
from datetime import datetime,timezone
from pathlib import Path
bundle=Path('<CANDIDATE>/build/releaseAll/jmlx-mega-bundle.zip')
output=Path('<PUBLICATION>/central-downloads')
output.mkdir(exist_ok=True)
def sha_stream(stream):
 h=hashlib.sha256()
 for chunk in iter(lambda:stream.read(1024*1024),b''): h.update(chunk)
 return h.hexdigest()
with bundle.open('rb') as stream: assert sha_stream(stream)=='139bff18f638136a34a1e61de942322a1d5523a821deca8b282b05b9ca3a500c'
with zipfile.ZipFile(bundle) as z:
 entries=[]
 for name in sorted(z.namelist()):
  if name.endswith(('/','.md5','.sha1')): continue
  assert name.startswith('se/alipsa/') and '..' not in name.split('/')
  with z.open(name) as stream: expected=sha_stream(stream)
  entries.append((name,expected))
assert len(entries)==90,len(entries)
def verify(entry):
 name,expected=entry
 url='https://repo.maven.apache.org/maven2/'+name
 target=output/name
 target.parent.mkdir(parents=True,exist_ok=True)
 try:
  request=urllib.request.Request(url,headers={'User-Agent':'jmlx-release-verification/8.4'})
  with urllib.request.urlopen(request,timeout=90) as response,target.open('wb') as stream:
   for chunk in iter(lambda:response.read(1024*1024),b''): stream.write(chunk)
  with target.open('rb') as stream: actual=sha_stream(stream)
  return {'path':name,'expectedSha256':expected,'downloadedSha256':actual,'bytes':target.stat().st_size,'matches':actual==expected}
 except Exception as e: return {'path':name,'expectedSha256':expected,'matches':False,'error':str(e)}
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor: results=list(executor.map(verify,entries))
report={'schema':'jmlx-central-bundle-comparison-1','recordedAt':datetime.now(timezone.utc).isoformat(),'source':'https://repo.maven.apache.org/maven2/','bundleSha256':'139bff18f638136a34a1e61de942322a1d5523a821deca8b282b05b9ca3a500c','scope':'All 45 publication artifacts and 45 signatures; checksum sidecars excluded.','files':results,'allMatch':all(x['matches'] for x in results)}
p=output.parent/'central-bundle-comparison.json'; p.write_text(json.dumps(report,indent=2)+'\n')
print(f"Central comparison: {sum(x['matches'] for x in results)}/{len(results)} match")
for x in results:
 if not x['matches']: print(x['path'],x.get('error','digest differs'))
sys.exit(0 if report['allMatch'] else 1)

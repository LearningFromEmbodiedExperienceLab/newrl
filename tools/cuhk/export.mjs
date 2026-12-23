// Execute the pinned, self-contained CUHK Roam page in a local browser.
import {readFileSync,writeFileSync,mkdirSync} from 'node:fs';
import {createHash,randomUUID} from 'node:crypto';
import {spawn} from 'node:child_process';
import {createServer} from 'node:http';
const [file,out,site="mall"]=process.argv.slice(2);
const source=readFileSync(file,'utf8');
if(createHash('sha256').update(source).digest('hex')!=='1617eed1f57bc8130255dedd78d448b39cd02f9babf89fe8aa6119d883e79b96')throw Error('Expected d30707d CUHK Roam index.html');
mkdirSync(out,{recursive:true});
const token='/'+randomUUID();
if(!["mall","chapel"].includes(site))throw Error("Unknown site");
const hook="const siteId="+JSON.stringify(site)+";"+readFileSync(new URL('capture.js',import.meta.url),'utf8');
const html=source.replace("function finish(kind){","window.stoneMaps=[granite,slabs,skyline]; function finish(kind){").replace(/start\(\);\s*<\/script>\s*<\/body><\/html>\s*$/,()=>hook+'</script></body></html>');
const server=createServer(async(req,res)=>{
 if(req.url!==token){res.writeHead(404).end();return}
 if(req.method==='GET'){res.setHeader('Content-Type','text/html; charset=utf-8');res.end(html);return}
 const data=[];
 for await(const chunk of req)data.push(chunk);
 const name=req.headers['x-file'];
 if(name==='error'||name==='done'){
    console.log(Buffer.concat(data).toString());res.end();finish(name==='error'?1:0);return
 }
 if(!/^(scene\.json|(?:view|sky|material)[0-9]+\.png)$/.test(name))throw Error(name);
 writeFileSync(out+'/'+name,Buffer.concat(data));console.log(name);res.end();
});
let chrome;
function finish(code){chrome.kill();server.close();process.exit(code)}
server.listen(0,'127.0.0.1',()=>{
 chrome=spawn(process.env.CHROME||'chromium',['--headless','--enable-unsafe-swiftshader','--use-angle=swiftshader','--disable-dev-shm-usage','--no-first-run','--user-data-dir=/tmp/cuhk-'+randomUUID(),'http://127.0.0.1:'+server.address().port+token],{stdio:'inherit'});
 chrome.on('exit',()=>finish(1));
 setTimeout(()=>finish(1),180000);
});

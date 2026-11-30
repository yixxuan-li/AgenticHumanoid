// Render the actual native SPZ through the same local Spark viewer users open.
import fs from 'node:fs';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
const args=process.argv.slice(2);
const value=(flag)=>args[args.indexOf(flag)+1];
if(!args.includes('--url')||!args.includes('--output'))throw Error('Use --url LOCAL_URL --output DIRECTORY [--views source_000,source_007]');
const url=value('--url');
if(!/^http:\/\/127\.0\.0\.1:\d+\//.test(url))throw Error('Review only a local viewer');
const out=value('--output');fs.mkdirSync(out,{recursive:true});
const views=args.includes('--views')?value('--views').split(','):['source_000','source_007'];
const modules=process.env.ATLAS_RENDER_NODE_MODULES??'/tmp/worldlabs_viewer/node_modules';
const {chromium}=await import(pathToFileURL(path.join(modules,'playwright/index.mjs')).href);
const browser=await chromium.launch({executablePath:process.env.ATLAS_CHROME??'/usr/bin/google-chrome',headless:true,
  args:['--no-sandbox','--disable-gpu-sandbox','--use-gl=angle','--use-angle=gl','--ignore-gpu-blocklist']});
try{
 const page=await browser.newPage({viewport:{width:960,height:720}});
 await page.goto(url);
 await page.waitForFunction(()=>window.viewerReady===true,null,{timeout:120000});
 const count=await page.evaluate(()=>window.splatCount);
 if(!(count>0))throw Error('No native splats loaded');
 const records=[];
 for(const view of views){
  if(!/^source_\d+$/.test(view))throw Error('Expected source-camera view');
  await page.evaluate(name=>window.setView(name),view);
  await page.waitForTimeout(1200);
  await page.screenshot({path:path.join(out,view+'.png')});
  records.push({view,state:await page.evaluate(()=>window.viewerState())});
 }
 fs.writeFileSync(path.join(out,'native_splat_review.json'),JSON.stringify({renderer:'Spark native SPZ / Chrome WebGL',splat_count:count,views:records,visual_review_required:true},null,2));
 console.log('Rendered',count,'native splats from',records.length,'source views');
}finally{await browser.close();}

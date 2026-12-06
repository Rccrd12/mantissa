// The answer being written, in light ink (serve/web/ink.js inkUpTo): what shows chases what arrived at a steady pace,
// never ahead of it, cut after a whole word; complete, or with Smooth writing off, everything shows at once.
//   node tools/test_chat_ink.mjs
import assert from 'node:assert/strict';
import {pathToFileURL, fileURLToPath} from 'node:url';
const root=process.argv[2] || fileURLToPath(new URL('..',import.meta.url));
globalThis.document={addEventListener:()=>{},hidden:false,getElementById:()=>null};
globalThis.window=globalThis;
globalThis.matchMedia=()=>({matches:false,addEventListener:()=>{}});
globalThis.localStorage={getItem:()=>null,setItem:()=>{},removeItem:()=>{}};
globalThis.location={origin:'http://x',href:'http://x/',search:'',hash:''};
let now=1000;
globalThis.performance={now:()=>now};
const {savePrefs}=await import(pathToFileURL(root+'/serve/web/state.js'));
const {inkUpTo,inkBehind}=await import(pathToFileURL(root+'/serve/web/ink.js'));

const words='uno due tre quattro cinque sei sette otto nove dieci '.repeat(30);
const m={text:'',reasoning:''};
assert.equal(inkUpTo(m,true),0,'nothing yet');
m.text=words.slice(0,20);
assert.equal(inkUpTo(m,true),0,'the first words start from nothing');
let last=0;
for(let k=1;k<=15;k++){
  now+=100;
  m.text=words.slice(0,20+k*30);                          // 300 characters a second, in bursts of a repaint
  const n=inkUpTo(m,true);
  assert.ok(n>=last,'it never goes back');
  assert.ok(n<=m.text.length,'never ahead of what arrived');
  assert.ok(n===m.text.length || /\s/.test(m.text[n]),`cut after a whole word (${n})`);
  last=n;
}
assert.ok(m.text.length-last<=0.35*300+30,`at most about LAG behind (${m.text.length-last} characters)`);
assert.ok(inkBehind(m),'still behind: the page repaints again without new tokens');
for(let k=0;k<20;k++){now+=100;inkUpTo(m,true);}
assert.equal(inkUpTo(m,true),m.text.length,'it catches up once nothing more comes');
assert.ok(!inkBehind(m));

// slow arrivals: at least MIN_PACE, so one word never waits long
const s={text:'',reasoning:''};
s.text='a ';inkUpTo(s,true);
s.text='alfa beta gamma delta epsilon zeta eta theta iota kappa ';
now+=100;const a=inkUpTo(s,true);now+=100;const b=inkUpTo(s,true);
assert.ok(b>a,'it moves on between repaints');

// done: all of it
const d={text:'',reasoning:''};
d.text='primo ';inkUpTo(d,true);d.text='primo secondo terzo';
assert.equal(inkUpTo(d,false),d.text.length,'a finished answer shows whole');

// an answer found already under way (a reload) shows as far as it got
const r={text:words,reasoning:''};
assert.equal(inkUpTo(r,true),words.length);

// Smooth writing off: as it arrives
savePrefs({ink:false});
const o={text:'',reasoning:''};
o.text='uno due tre';
assert.equal(inkUpTo(o,true),o.text.length);
assert.ok(!inkBehind(o));
console.log('ok');
